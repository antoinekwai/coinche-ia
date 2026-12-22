#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

constexpr int kCards = 32;
constexpr std::size_t kTableSize = 1u << 20;

constexpr int kTrumpOrder[8] = {0, 1, 6, 4, 7, 2, 3, 5};
constexpr int kPlainOrder[8] = {0, 1, 2, 6, 3, 4, 5, 7};
constexpr int kTrumpPoints[8] = {0, 0, 14, 10, 20, 3, 4, 11};
constexpr int kPlainPoints[8] = {0, 0, 0, 10, 2, 3, 4, 11};
constexpr int kTrumpDescending[8] = {4, 2, 7, 3, 6, 5, 1, 0};
constexpr int kPlainDescending[8] = {7, 3, 6, 5, 4, 2, 1, 0};

struct Trick {
    int players[4] = {0, 0, 0, 0};
    int cards[4] = {0, 0, 0, 0};
    int length = 0;
};

struct Rules {
    int trump = 0;
    int dix_de_der = 10;
    bool monter_partenaire = true;
    bool couper_partenaire = false;
};

struct Contract {
    int value = 0;
    int attacking_team = 0;
    int points_so_far = 0;
    int tricks_so_far = 0;
    bool belote = false;
    bool capot = false;
    int belote_points = 20;
};

struct TTEntry {
    uint64_t key = 0;
    uint32_t generation = 0;
    int16_t score = 0;
    uint8_t flag = 0;
};

struct SortedSuitCards {
    uint8_t length = 0;
    uint8_t ranks[8] = {};
};

enum TTFlag : uint8_t { EXACT = 0, LOWERBOUND = 1, UPPERBOUND = 2 };

std::array<TTEntry, kTableSize> g_table{};
std::array<std::array<uint64_t, kCards>, 4> g_zobrist{};
std::array<uint64_t, 4> g_leader_zobrist{};
std::array<int8_t, 256> kHighestTrumpOrder{};
std::array<std::array<uint8_t, 256>, 9> kHigherTrumpsMask{};
std::array<std::array<SortedSuitCards, 256>, 2> kSortedSuitCards{};
std::once_flag g_init_flag;
uint32_t g_generation = 0;

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint64_t mix_value(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

void initialize() {
    uint64_t seed = 0x6a09e667f3bcc909ULL;
    for (auto& player : g_zobrist) {
        for (auto& value : player) value = splitmix64(seed);
    }
    for (auto& value : g_leader_zobrist) value = splitmix64(seed);

    for (int byte = 0; byte < 256; ++byte) {
        int highest = -1;
        for (int rank = 0; rank < 8; ++rank) {
            if (byte & (1 << rank)) highest = std::max(highest, kTrumpOrder[rank]);
        }
        kHighestTrumpOrder[byte] = static_cast<int8_t>(highest);

        for (int minimum_order = 0; minimum_order <= 8; ++minimum_order) {
            uint8_t higher = 0;
            for (int rank = 0; rank < 8; ++rank) {
                if ((byte & (1 << rank)) && kTrumpOrder[rank] >= minimum_order) {
                    higher |= static_cast<uint8_t>(1u << rank);
                }
            }
            kHigherTrumpsMask[minimum_order][byte] = higher;
        }

        for (int kind = 0; kind < 2; ++kind) {
            const int* order = kind == 1 ? kTrumpDescending : kPlainDescending;
            SortedSuitCards& sorted = kSortedSuitCards[kind][byte];
            for (int i = 0; i < 8; ++i) {
                const int rank = order[i];
                if (byte & (1 << rank)) {
                    sorted.ranks[sorted.length++] = static_cast<uint8_t>(rank);
                }
            }
        }
    }
}

void begin_generation() {
    std::call_once(g_init_flag, initialize);
    ++g_generation;
    if (g_generation == 0) {
        for (auto& entry : g_table) entry.generation = 0;
        g_generation = 1;
    }
}

inline int suit_of(int card) { return card >> 3; }
inline int rank_of(int card) { return card & 7; }
inline uint32_t card_bit(int card) { return uint32_t{1} << card; }

inline int card_points(int card, int trump) {
    const int rank = rank_of(card);
    return suit_of(card) == trump ? kTrumpPoints[rank] : kPlainPoints[rank];
}

inline uint8_t suit_byte(uint32_t mask, int suit) {
    return static_cast<uint8_t>((mask >> (suit * 8)) & 0xffu);
}

int card_force(int card, int lead_suit, int trump) {
    if (suit_of(card) == trump) return 100 + kTrumpOrder[rank_of(card)];
    if (suit_of(card) == lead_suit) return kPlainOrder[rank_of(card)];
    return -1;
}

int trick_winner(const Trick& trick, int trump) {
    const int lead_suit = suit_of(trick.cards[0]);
    int best = 0;
    int best_force = card_force(trick.cards[0], lead_suit, trump);
    for (int i = 1; i < trick.length; ++i) {
        const int force = card_force(trick.cards[i], lead_suit, trump);
        if (force > best_force) {
            best = i;
            best_force = force;
        }
    }
    return trick.players[best];
}

uint32_t trick_mask(const Trick& trick) {
    uint32_t mask = 0;
    for (int i = 0; i < trick.length; ++i) mask |= card_bit(trick.cards[i]);
    return mask;
}

int count_cards(const std::array<uint32_t, 4>& hands) {
    return __builtin_popcount(hands[0]) + __builtin_popcount(hands[1]) +
           __builtin_popcount(hands[2]) + __builtin_popcount(hands[3]);
}

uint32_t legal_moves(const std::array<uint32_t, 4>& hands, const Trick& trick,
                     int player, const Rules& rules) {
    const uint32_t hand = hands[player];
    if (trick.length == 0) return hand;

    const int lead_suit = suit_of(trick.cards[0]);
    const bool partner_master = trick_winner(trick, rules.trump) == ((player + 2) & 3);
    const uint8_t trump_byte = suit_byte(hand, rules.trump);
    const uint8_t led_byte = suit_byte(hand, lead_suit);
    const uint8_t trick_trumps = suit_byte(trick_mask(trick), rules.trump);
    const int highest_trump = kHighestTrumpOrder[trick_trumps];
    const uint8_t higher_trumps = kHigherTrumpsMask[highest_trump + 1][trump_byte];
    const uint32_t trump_mask = static_cast<uint32_t>(trump_byte) << (rules.trump * 8);
    const uint32_t led_mask = static_cast<uint32_t>(led_byte) << (lead_suit * 8);
    const uint32_t higher_trump_mask =
        static_cast<uint32_t>(higher_trumps) << (rules.trump * 8);

    if (lead_suit == rules.trump) {
        if (trump_byte == 0) return hand;
        const bool must_overtrump = rules.monter_partenaire || !partner_master;
        return must_overtrump && higher_trumps ? higher_trump_mask : trump_mask;
    }

    if (led_byte) return led_mask;
    if (partner_master && !rules.couper_partenaire) return hand;
    if (higher_trumps) return higher_trump_mask;
    if (trump_byte) return trump_mask;
    return hand;
}

uint32_t prune_equivalent_moves(uint32_t moves, const std::array<uint32_t, 4>& hands,
                                const Trick& trick, int player, int trump) {
    const uint32_t external = trick_mask(trick) |
        hands[(player + 1) & 3] | hands[(player + 2) & 3] | hands[(player + 3) & 3];
    for (int suit = 0; suit < 4; ++suit) {
        uint8_t move_byte = suit_byte(moves, suit);
        const uint8_t external_byte = suit_byte(external, suit);
        if (suit == trump) {
            if ((move_byte & 0x03u) == 0x03u) move_byte &= static_cast<uint8_t>(~0x01u);
        } else {
            if ((move_byte & 0x03u) == 0x03u) move_byte &= static_cast<uint8_t>(~0x01u);
            if ((move_byte & 0x06u) == 0x06u) move_byte &= static_cast<uint8_t>(~0x02u);
            if ((move_byte & 0x05u) == 0x05u && !(external_byte & 0x02u)) {
                move_byte &= static_cast<uint8_t>(~0x01u);
            }
        }
        const uint32_t byte_mask = uint32_t{0xff} << (suit * 8);
        moves = (moves & ~byte_mask) | (static_cast<uint32_t>(move_byte) << (suit * 8));
    }
    return moves;
}

void append_ordered_suit(uint32_t moves, int suit, int kind,
                         int ordered[kCards], int& count) {
    const SortedSuitCards& sorted = kSortedSuitCards[kind][suit_byte(moves, suit)];
    for (int i = 0; i < sorted.length; ++i) {
        ordered[count++] = suit * 8 + sorted.ranks[i];
    }
}

uint64_t position_hash(const std::array<uint32_t, 4>& hands, int leader,
                      const Contract* contract) {
    uint64_t hash = g_leader_zobrist[leader & 3];
    for (int player = 0; player < 4; ++player) {
        uint32_t hand = hands[player];
        while (hand) {
            const int card = __builtin_ctz(hand);
            hand &= hand - 1;
            hash ^= g_zobrist[player][card];
        }
    }
    if (contract) {
        uint64_t context = static_cast<uint32_t>(contract->value);
        context = (context << 8) ^ static_cast<uint32_t>(contract->attacking_team);
        context = (context << 16) ^ static_cast<uint32_t>(contract->points_so_far);
        context = (context << 8) ^ static_cast<uint32_t>(
            contract->capot ? contract->tricks_so_far : 0);
        context = (context << 1) ^ static_cast<uint32_t>(contract->belote);
        context = (context << 1) ^ static_cast<uint32_t>(contract->capot);
        context = (context << 8) ^ static_cast<uint32_t>(contract->belote_points);
        hash ^= mix_value(context);
    }
    return hash;
}

struct Search {
    Rules rules;
    Contract contract;
    bool with_contract = false;
    long long nodes = 0;

    int minimax(std::array<uint32_t, 4>& hands, Trick& trick, int leader,
                int alpha, int beta) {
        ++nodes;
        if (trick.length == 4) {
            const int winner = trick_winner(trick, rules.trump);
            int points = 0;
            for (int i = 0; i < 4; ++i) points += card_points(trick.cards[i], rules.trump);
            const int cards_left = count_cards(hands);
            if (cards_left == 0) points += rules.dix_de_der;
            const int gain_02 = (winner & 1) == 0 ? points : -points;
            const int gain_att = (winner & 1) == contract.attacking_team ? points : 0;

            if (cards_left == 0) {
                if (!with_contract) return gain_02;
                const bool success = contract.capot
                    ? contract.tricks_so_far +
                        ((winner & 1) == contract.attacking_team ? 1 : 0) == 8
                    : contract.points_so_far + gain_att +
                        (contract.belote ? contract.belote_points : 0) >= contract.value;
                const bool team_02_wins = contract.attacking_team == 0 ? success : !success;
                return (team_02_wins ? 1000 : -1000) + gain_02;
            }

            Contract next_contract = contract;
            if (with_contract) {
                next_contract.points_so_far += gain_att;
                if ((winner & 1) == contract.attacking_team) ++next_contract.tricks_so_far;
            }
            const Contract previous = contract;
            contract = next_contract;
            Trick empty;
            const int continuation = minimax(hands, empty, winner,
                                             alpha - gain_02, beta - gain_02);
            contract = previous;
            return gain_02 + continuation;
        }

        const bool at_trick_start = trick.length == 0;
        const uint64_t key = at_trick_start
            ? position_hash(hands, leader, with_contract ? &contract : nullptr)
            : 0;
        TTEntry* entry = at_trick_start ? &g_table[key & (kTableSize - 1)] : nullptr;
        const int original_alpha = alpha;
        const int original_beta = beta;
        if (entry && entry->generation == g_generation && entry->key == key) {
            if (entry->flag == EXACT) return entry->score;
            if (entry->flag == LOWERBOUND) alpha = std::max(alpha, static_cast<int>(entry->score));
            else if (entry->flag == UPPERBOUND) beta = std::min(beta, static_cast<int>(entry->score));
            if (alpha >= beta) return entry->score;
        }

        const int player = (leader + trick.length) & 3;
        uint32_t moves = legal_moves(hands, trick, player, rules);
        moves = prune_equivalent_moves(moves, hands, trick, player, rules.trump);
        if (moves == 0) return 0;

        int ordered[kCards];
        int move_count = 0;
        const int lead_suit = trick.length ? suit_of(trick.cards[0]) : -1;
        append_ordered_suit(moves, rules.trump, 1, ordered, move_count);
        if (lead_suit >= 0 && lead_suit != rules.trump) {
            append_ordered_suit(moves, lead_suit, 0, ordered, move_count);
        }
        for (int suit = 0; suit < 4; ++suit) {
            if (suit != rules.trump && suit != lead_suit) {
                append_ordered_suit(moves, suit, 0, ordered, move_count);
            }
        }

        const bool maximize = (player & 1) == 0;
        int best = maximize ? -100000 : 100000;
        for (int i = 0; i < move_count; ++i) {
            const int card = ordered[i];
            hands[player] &= ~card_bit(card);
            trick.players[trick.length] = player;
            trick.cards[trick.length] = card;
            ++trick.length;
            const int score = minimax(hands, trick, leader, alpha, beta);
            --trick.length;
            hands[player] |= card_bit(card);

            if (maximize) {
                best = std::max(best, score);
                alpha = std::max(alpha, best);
            } else {
                best = std::min(best, score);
                beta = std::min(beta, best);
            }
            if (beta <= alpha) break;
        }

        if (entry) {
            entry->key = key;
            entry->generation = g_generation;
            entry->score = static_cast<int16_t>(best);
            entry->flag = best <= original_alpha ? UPPERBOUND
                        : best >= original_beta ? LOWERBOUND : EXACT;
        }
        return best;
    }
};

struct CapotSearch {
    Rules rules;
    int attacking_team = 0;
    long long nodes = 0;

    int solve(std::array<uint32_t, 4>& hands, Trick& trick, int leader) {
        ++nodes;
        if (trick.length == 4) {
            const int winner = trick_winner(trick, rules.trump);
            if ((winner & 1) != attacking_team) return 0;
            if (count_cards(hands) == 0) return 1;
            Trick empty;
            return solve(hands, empty, winner);
        }

        const bool at_trick_start = trick.length == 0;
        const uint64_t key = at_trick_start
            ? position_hash(hands, leader, nullptr)
            : 0;
        TTEntry* entry = at_trick_start
            ? &g_table[key & (kTableSize - 1)]
            : nullptr;
        if (entry && entry->generation == g_generation && entry->key == key) {
            return entry->score != 0;
        }

        const int player = (leader + trick.length) & 3;
        uint32_t moves = legal_moves(hands, trick, player, rules);
        moves = prune_equivalent_moves(moves, hands, trick, player, rules.trump);
        if (moves == 0) return 0;

        int ordered[kCards];
        int move_count = 0;
        const int lead_suit = trick.length ? suit_of(trick.cards[0]) : -1;
        for (int card = 0; card < kCards; ++card) {
            if (moves & card_bit(card)) ordered[move_count++] = card;
        }
        const bool attacking = (player & 1) == attacking_team;
        std::stable_sort(ordered, ordered + move_count, [&](int left, int right) {
            const bool left_trump = suit_of(left) == rules.trump;
            const bool right_trump = suit_of(right) == rules.trump;
            if (attacking) {
                if (left_trump != right_trump) return left_trump;
                if (left_trump) {
                    return kTrumpOrder[rank_of(left)] > kTrumpOrder[rank_of(right)];
                }
                const bool left_ace = rank_of(left) == 7;
                const bool right_ace = rank_of(right) == 7;
                if (left_ace != right_ace) return left_ace;
                return kPlainOrder[rank_of(left)] > kPlainOrder[rank_of(right)];
            }

            if (lead_suit == rules.trump) {
                if (left_trump != right_trump) return left_trump;
                if (left_trump) {
                    return kTrumpOrder[rank_of(left)] > kTrumpOrder[rank_of(right)];
                }
            }
            const bool left_ace = !left_trump && rank_of(left) == 7;
            const bool right_ace = !right_trump && rank_of(right) == 7;
            if (left_ace != right_ace) return left_ace;
            if (left_trump != right_trump) return left_trump;
            if (left_trump) {
                return kTrumpOrder[rank_of(left)] > kTrumpOrder[rank_of(right)];
            }
            if (lead_suit >= 0 && suit_of(left) == lead_suit &&
                suit_of(right) != lead_suit) return true;
            if (lead_suit >= 0 && suit_of(right) == lead_suit &&
                suit_of(left) != lead_suit) return false;
            return kPlainOrder[rank_of(left)] > kPlainOrder[rank_of(right)];
        });

        int result = attacking ? 0 : 1;
        for (int i = 0; i < move_count; ++i) {
            const int card = ordered[i];
            hands[player] &= ~card_bit(card);
            trick.players[trick.length] = player;
            trick.cards[trick.length] = card;
            ++trick.length;
            const int child = solve(hands, trick, leader);
            --trick.length;
            hands[player] |= card_bit(card);

            if (attacking && child) {
                result = 1;
                break;
            }
            if (!attacking && !child) {
                result = 0;
                break;
            }
        }

        if (entry) {
            entry->key = key;
            entry->generation = g_generation;
            entry->score = static_cast<int16_t>(result);
            entry->flag = EXACT;
        }
        return result;
    }
};

int run_solver_keep_tt(const uint32_t input_hands[4], const int trick_players[4],
                       const int trick_cards[4], int trick_length, int leader,
                       const Rules& rules, const Contract& contract,
                       bool with_contract, long long* out_nodes) {
    std::array<uint32_t, 4> hands = {
        input_hands[0], input_hands[1], input_hands[2], input_hands[3]
    };
    Trick trick;
    trick.length = trick_length;
    for (int i = 0; i < trick_length; ++i) {
        trick.players[i] = trick_players[i];
        trick.cards[i] = trick_cards[i];
    }
    Search search{rules, contract, with_contract, 0};
    const int result = search.minimax(hands, trick, leader, -100000, 100000);
    if (out_nodes) *out_nodes = search.nodes;
    return result;
}

int run_solver(const uint32_t input_hands[4], const int trick_players[4],
               const int trick_cards[4], int trick_length, int leader,
               const Rules& rules, const Contract& contract, bool with_contract,
               long long* out_nodes) {
    begin_generation();
    return run_solver_keep_tt(input_hands, trick_players, trick_cards, trick_length,
                              leader, rules, contract, with_contract, out_nodes);
}

int run_capot_solver(const uint32_t input_hands[4], int leader,
                     const Rules& rules, int attacking_team,
                     long long* out_nodes) {
    begin_generation();
    std::array<uint32_t, 4> hands = {
        input_hands[0], input_hands[1], input_hands[2], input_hands[3]
    };
    Trick trick;
    CapotSearch search{rules, attacking_team, 0};
    const int result = search.solve(hands, trick, leader);
    if (out_nodes) *out_nodes = search.nodes;
    return result;
}

}  // namespace

extern "C" int cpp_minimax(const uint32_t mains[4], const int pli_joueurs[4],
                           const int pli_cartes[4], int pli_len, int premier,
                           int atout, int dix_de_der, int monter_partenaire,
                           int couper_partenaire, long long* out_noeuds) {
    const Rules rules{atout, dix_de_der, monter_partenaire != 0, couper_partenaire != 0};
    return run_solver(mains, pli_joueurs, pli_cartes, pli_len, premier,
                      rules, Contract{}, false, out_noeuds);
}

extern "C" int cpp_minimax_contrat(const uint32_t mains[4],
                                   const int pli_joueurs[4], const int pli_cartes[4],
                                   int pli_len, int premier, int atout,
                                   int val_contrat, int camp_att, int pts_cumules_att,
                                   int plis_cumules_att, int belote_att, int est_capot,
                                   int points_belote, int dix_de_der,
                                   int monter_partenaire, int couper_partenaire,
                                   long long* out_noeuds) {
    const Rules rules{atout, dix_de_der, monter_partenaire != 0, couper_partenaire != 0};
    const Contract contract{val_contrat, camp_att, pts_cumules_att, plis_cumules_att,
                            belote_att != 0, est_capot != 0, points_belote};
    return run_solver(mains, pli_joueurs, pli_cartes, pli_len, premier,
                      rules, contract, true, out_noeuds);
}

extern "C" int cpp_capot_exact(const uint32_t mains[4], int premier,
                                int atout, int camp_att,
                                int monter_partenaire, int couper_partenaire,
                                long long* out_noeuds) {
    const Rules rules{atout, 10, monter_partenaire != 0, couper_partenaire != 0};
    return run_capot_solver(mains, premier, rules, camp_att, out_noeuds);
}

extern "C" double cpp_taux_capot_mondes(
    int nb_mondes, const uint32_t* mondes_mains, int premier, int atout,
    int camp_att, int monter_partenaire, int couper_partenaire) {
    if (nb_mondes <= 0) return 0.0;
    const Rules rules{atout, 10, monter_partenaire != 0, couper_partenaire != 0};
    int successes = 0;
    for (int world = 0; world < nb_mondes; ++world) {
        successes += run_capot_solver(
            mondes_mains + world * 4, premier, rules, camp_att, nullptr
        );
    }
    return static_cast<double>(successes) / nb_mondes;
}

extern "C" void cpp_evaluer_coups_mondes(
    int nb_mondes, const uint32_t* mondes_mains, const int pli_joueurs[4],
    const int pli_cartes[4], int pli_len, int premier, int joueur_actif,
    const int* coups_candidats, int nb_coups, int atout, int val_contrat,
    int camp_att, int pts_cumules_att, int plis_cumules_att,
    const int* belote_att_par_monde, int est_capot, int points_belote,
    int dix_de_der, int monter_partenaire, int couper_partenaire,
    double* out_scores_moyens) {
    std::vector<double> totals(nb_coups > 0 ? nb_coups : 0, 0.0);
    const Rules rules{atout, dix_de_der, monter_partenaire != 0, couper_partenaire != 0};
    for (int world = 0; world < nb_mondes; ++world) {
        begin_generation();
        const Contract contract{val_contrat, camp_att, pts_cumules_att,
                                plis_cumules_att,
                                belote_att_par_monde[world] != 0,
                                est_capot != 0, points_belote};
        for (int move = 0; move < nb_coups; ++move) {
            uint32_t hands[4];
            std::memcpy(hands, mondes_mains + world * 4, sizeof(hands));
            int trick_players[4] = {0, 0, 0, 0};
            int trick_cards[4] = {0, 0, 0, 0};
            for (int i = 0; i < pli_len; ++i) {
                trick_players[i] = pli_joueurs[i];
                trick_cards[i] = pli_cartes[i];
            }
            const int candidate = coups_candidats[move];
            if (candidate < 0 || candidate >= kCards ||
                !(hands[joueur_actif] & card_bit(candidate))) {
                continue;
            }
            hands[joueur_actif] &= ~card_bit(candidate);
            trick_players[pli_len] = joueur_actif;
            trick_cards[pli_len] = candidate;
            long long ignored_nodes = 0;
            const int result = run_solver_keep_tt(
                hands, trick_players, trick_cards, pli_len + 1, premier,
                rules, contract, true, &ignored_nodes);
            totals[move] += (joueur_actif & 1) ? -result : result;
        }
    }
    for (int move = 0; move < nb_coups; ++move) {
        out_scores_moyens[move] = nb_mondes > 0 ? totals[move] / nb_mondes : 0.0;
    }
}
