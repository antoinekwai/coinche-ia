#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr int kCards = 32;
constexpr int kTotalCardPoints = 152;
constexpr int kTrumpOrder[8] = {0, 1, 6, 4, 7, 2, 3, 5};
constexpr int kPlainOrder[8] = {0, 1, 2, 6, 3, 4, 5, 7};
constexpr int kTrumpPoints[8] = {0, 0, 14, 10, 20, 3, 4, 11};
constexpr int kPlainPoints[8] = {0, 0, 0, 10, 2, 3, 4, 11};

struct Trick {
    int players[4] = {-1, -1, -1, -1};
    int cards[4] = {-1, -1, -1, -1};
    int length = 0;
};

struct Rules {
    int trump;
    int dix_de_der;
    bool monter_partenaire;
    bool couper_partenaire;
};

struct State {
    std::array<uint32_t, 4> hands{};
    Trick trick;
    int leader = 0;
    int player = 0;
    int attacking_team = 0;
    int contract_value = 80;
    int points_attack = 0;
    int tricks_attack = 0;
    int points_team[2] = {0, 0};
    int tricks_team[2] = {0, 0};
    bool capot = false;
    bool belote_attack = false;
};

struct Node {
    int parent = -1;
    int move = -1;
    int player = -1;
    uint32_t visits = 0;
    uint32_t avail_count = 0;
    double reward_sum = 0.0;
    int first_child = -1;
    int next_sibling = -1;
};

struct MoveList {
    int cards[8]{};
    int size = 0;
};

int g_trump_force[4][8]{};
int g_plain_force[4][8]{};
int g_card_points[4][4][8]{};

void initialize_tables() {
    for (int trump = 0; trump < 4; ++trump) {
        for (int suit = 0; suit < 4; ++suit) {
            for (int rank = 0; rank < 8; ++rank) {
                g_trump_force[suit][rank] = kTrumpOrder[rank];
                g_plain_force[suit][rank] = kPlainOrder[rank];
                g_card_points[trump][suit][rank] =
                    suit == trump ? kTrumpPoints[rank] : kPlainPoints[rank];
            }
        }
    }
}

inline int suit_of(int card) { return card >> 3; }
inline int rank_of(int card) { return card & 7; }
inline uint32_t card_bit(int card) { return uint32_t{1} << card; }

inline int card_points(int card, int trump) {
    return g_card_points[trump][suit_of(card)][rank_of(card)];
}

inline int card_force(int card, int lead_suit, int trump) {
    const int suit = suit_of(card);
    const int rank = rank_of(card);
    if (suit == trump) return 100 + g_trump_force[suit][rank];
    if (suit == lead_suit) return g_plain_force[suit][rank];
    return -1;
}

int trick_winner_index(const Trick& trick, int trump) {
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
    return best;
}

int trick_winner(const Trick& trick, int trump) {
    return trick.players[trick_winner_index(trick, trump)];
}

uint32_t trick_mask(const Trick& trick) {
    uint32_t mask = 0;
    for (int i = 0; i < trick.length; ++i) mask |= card_bit(trick.cards[i]);
    return mask;
}

uint8_t suit_byte(uint32_t mask, int suit) {
    return static_cast<uint8_t>((mask >> (suit * 8)) & 0xffu);
}

uint32_t higher_trump_mask(uint8_t hand_trumps, int threshold, int trump) {
    uint8_t higher = 0;
    for (int rank = 0; rank < 8; ++rank) {
        if ((hand_trumps & (1u << rank)) &&
            kTrumpOrder[rank] > threshold) {
            higher |= static_cast<uint8_t>(1u << rank);
        }
    }
    return static_cast<uint32_t>(higher) << (trump * 8);
}

uint32_t legal_moves(const State& state, const Rules& rules, int player) {
    const uint32_t hand = state.hands[player];
    if (state.trick.length == 0) return hand;

    const int lead_suit = suit_of(state.trick.cards[0]);
    const bool partner_master =
        trick_winner(state.trick, rules.trump) == ((player + 2) & 3);
    const uint8_t trump_byte = suit_byte(hand, rules.trump);
    const uint8_t led_byte = suit_byte(hand, lead_suit);
    const uint8_t trick_trumps = suit_byte(trick_mask(state.trick), rules.trump);
    int highest_trump_order = -1;
    for (int rank = 0; rank < 8; ++rank) {
        if (trick_trumps & (1u << rank)) {
            highest_trump_order = std::max(highest_trump_order, kTrumpOrder[rank]);
        }
    }
    const uint32_t trump_mask =
        static_cast<uint32_t>(trump_byte) << (rules.trump * 8);
    if (lead_suit == rules.trump) {
        if (trump_byte == 0) return hand;
        const bool must_overtrump = rules.monter_partenaire || !partner_master;
        const uint32_t higher =
            higher_trump_mask(trump_byte, highest_trump_order, rules.trump);
        return must_overtrump && higher ? higher : trump_mask;
    }

    if (led_byte) return static_cast<uint32_t>(led_byte) << (lead_suit * 8);
    if (partner_master && !rules.couper_partenaire) return hand;
    const uint32_t higher =
        higher_trump_mask(trump_byte, highest_trump_order, rules.trump);
    if (higher) return higher;
    if (trump_byte) return trump_mask;
    return hand;
}

MoveList moves_from_mask(uint32_t mask) {
    MoveList result;
    while (mask) {
        const int card = __builtin_ctz(mask);
        mask &= mask - 1;
        result.cards[result.size++] = card;
    }
    return result;
}

int count_cards(const std::array<uint32_t, 4>& hands) {
    return __builtin_popcount(hands[0]) + __builtin_popcount(hands[1]) +
           __builtin_popcount(hands[2]) + __builtin_popcount(hands[3]);
}

int sum_points_in_hands(const std::array<uint32_t, 4>& hands, int trump) {
    int points = 0;
    for (uint32_t hand : hands) {
        while (hand) {
            const int card = __builtin_ctz(hand);
            hand &= hand - 1;
            points += card_points(card, trump);
        }
    }
    return points;
}

int sum_trick_points(const Trick& trick, int trump) {
    int points = 0;
    for (int i = 0; i < trick.length; ++i) {
        points += card_points(trick.cards[i], trump);
    }
    return points;
}

void play_card(State& state, int card, const Rules& rules) {
    state.hands[state.player] &= ~card_bit(card);
    state.trick.players[state.trick.length] = state.player;
    state.trick.cards[state.trick.length] = card;
    ++state.trick.length;

    if (state.trick.length == 4) {
        const int winner = trick_winner(state.trick, rules.trump);
        const int team = winner & 1;
        const int points = sum_trick_points(state.trick, rules.trump);
        state.points_team[team] += points;
        ++state.tricks_team[team];
        if (team == state.attacking_team) {
            state.points_attack += points;
            ++state.tricks_attack;
        }
        if (count_cards(state.hands) == 0) {
            state.points_team[team] += rules.dix_de_der;
            if (team == state.attacking_team) state.points_attack += rules.dix_de_der;
        }
        state.leader = winner;
        state.player = winner;
        state.trick = Trick{};
    } else {
        state.player = (state.player + 1) & 3;
    }
}

int lowest_cost_card(const MoveList& moves, int trump) {
    int best = moves.cards[0];
    for (int i = 1; i < moves.size; ++i) {
        const int card = moves.cards[i];
        if (card_points(card, trump) < card_points(best, trump) ||
            (card_points(card, trump) == card_points(best, trump) &&
             card < best)) {
            best = card;
        }
    }
    return best;
}

int opening_lead(const State& state, const MoveList& moves, const Rules& rules,
                 int attacking_team) {
    const int player = state.player;
    const uint32_t hand = state.hands[player];
    const uint32_t trumps = hand & (uint32_t{0xff} << (rules.trump * 8));
    const bool attacking = (player & 1) == attacking_team;

    if (attacking) {
        const int trump_count = __builtin_popcount(trumps);
        const bool has_strong =
            (trumps & (card_bit(rules.trump * 8 + 2) |
                       card_bit(rules.trump * 8 + 4) |
                       card_bit(rules.trump * 8 + 7))) != 0;
        if (trump_count > 0 && (has_strong || trump_count >= 2)) {
            int best = -1;
            for (int i = 0; i < moves.size; ++i) {
                const int card = moves.cards[i];
                if (suit_of(card) == rules.trump &&
                    (best < 0 || kTrumpOrder[rank_of(card)] >
                                     kTrumpOrder[rank_of(best)])) {
                    best = card;
                }
            }
            if (best >= 0) return best;
        }
    }

    for (int i = 0; i < moves.size; ++i) {
        const int card = moves.cards[i];
        if (suit_of(card) != rules.trump && rank_of(card) == 7) return card;
    }

    int best_small = -1;
    for (int i = 0; i < moves.size; ++i) {
        const int card = moves.cards[i];
        if (suit_of(card) == rules.trump) continue;
        if (!attacking && (rank_of(card) == 3 || rank_of(card) == 7)) continue;
        if (best_small < 0 || card_points(card, rules.trump) <
                                  card_points(best_small, rules.trump) ||
            (card_points(card, rules.trump) == card_points(best_small, rules.trump) &&
             kPlainOrder[rank_of(card)] < kPlainOrder[rank_of(best_small)])) {
            best_small = card;
        }
    }
    return best_small >= 0 ? best_small : lowest_cost_card(moves, rules.trump);
}

int tactical_playout_move(const State& state, const MoveList& moves,
                          const Rules& rules) {
    if (state.trick.length == 0) {
        return opening_lead(state, moves, rules, state.attacking_team);
    }

    const int current_winner = trick_winner(state.trick, rules.trump);
    const bool partner_master = current_winner == ((state.player + 2) & 3);
    const int partner = (state.player + 2) & 3;
    bool partner_has_top_trump = false;
    for (int i = 0; i < state.trick.length; ++i) {
        if (state.trick.players[i] == partner &&
            suit_of(state.trick.cards[i]) == rules.trump &&
            (rank_of(state.trick.cards[i]) == 4 ||
             rank_of(state.trick.cards[i]) == 7)) {
            partner_has_top_trump = true;
        }
    }

    if (partner_master &&
        (state.trick.length == 3 || partner_has_top_trump)) {
        int charge = -1;
        for (int i = 0; i < moves.size; ++i) {
            const int card = moves.cards[i];
            const int rank = rank_of(card);
            if (suit_of(card) != rules.trump && (rank == 3 || rank == 7) &&
                (charge < 0 || card_points(card, rules.trump) >
                                   card_points(charge, rules.trump))) {
                charge = card;
            }
        }
        if (charge >= 0) return charge;
        return lowest_cost_card(moves, rules.trump);
    }

    const int points_on_table = sum_trick_points(state.trick, rules.trump);
    int cheapest_winner = -1;
    for (int i = 0; i < moves.size; ++i) {
        const int card = moves.cards[i];
        Trick candidate = state.trick;
        candidate.players[candidate.length] = state.player;
        candidate.cards[candidate.length] = card;
        ++candidate.length;
        if (trick_winner(candidate, rules.trump) != state.player) continue;
        if (points_on_table == 0 && suit_of(card) == rules.trump &&
            card_points(card, rules.trump) >= 14) {
            continue;
        }
        if (cheapest_winner < 0 ||
            card_points(card, rules.trump) <
                card_points(cheapest_winner, rules.trump) ||
            (card_points(card, rules.trump) ==
                 card_points(cheapest_winner, rules.trump) &&
             card < cheapest_winner)) {
            cheapest_winner = card;
        }
    }
    if (cheapest_winner >= 0) return cheapest_winner;
    return lowest_cost_card(moves, rules.trump);
}

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int find_child(const std::vector<Node>& nodes, int parent, int move) {
    for (int child = nodes[parent].first_child; child >= 0;
         child = nodes[child].next_sibling) {
        if (nodes[child].move == move) return child;
    }
    return -1;
}

double terminal_reward(const State& state, int contract_value, bool capot,
                       bool belote_attack, int belote_points, int attacking_team) {
    const bool contract_success =
        capot ? state.tricks_attack == 8
              : state.points_attack + (belote_attack ? belote_points : 0) >=
                    contract_value;
    const bool team02_wins =
        attacking_team == 0 ? contract_success : !contract_success;
    const double point_difference =
        static_cast<double>(state.points_team[0] - state.points_team[1]);
    return (team02_wins ? 1.0 : -1.0) + 0.05 * (point_difference / 162.0);
}

}  // namespace

extern "C" int cpp_ismcts_choisir_coup(
    int nb_mondes, const uint32_t* mondes_mains, const int pli_joueurs[4],
    const int pli_cartes[4], int pli_len, int premier, int joueur_actif,
    int atout, int val_contrat, int camp_att, int pts_cumules_att,
    int plis_cumules_att, const int* belote_att_par_monde, int est_capot,
    int points_belote, int dix_de_der, int monter_partenaire,
    int couper_partenaire, int nb_iterations, double c_uct, uint64_t seed,
    int* out_coups, int* out_visites, double* out_valeurs,
    int* out_nb_coups) {
    if (out_nb_coups) *out_nb_coups = 0;
    if (nb_mondes <= 0 || !mondes_mains || !pli_joueurs || !pli_cartes ||
        !belote_att_par_monde || !out_coups || !out_visites || !out_valeurs ||
        !out_nb_coups || pli_len < 0 || pli_len > 3 || premier < 0 ||
        premier > 3 || joueur_actif < 0 || joueur_actif > 3 || atout < 0 ||
        atout > 3 || camp_att < 0 || camp_att > 1 || nb_iterations <= 0 ||
        c_uct < 0.0) {
        return -1;
    }
    initialize_tables();

    Rules rules{atout, dix_de_der, monter_partenaire != 0,
                couper_partenaire != 0};
    Trick initial_trick;
    initial_trick.length = pli_len;
    for (int i = 0; i < pli_len; ++i) {
        if (pli_joueurs[i] < 0 || pli_joueurs[i] > 3 ||
            pli_cartes[i] < 0 || pli_cartes[i] >= kCards) {
            return -1;
        }
        initial_trick.players[i] = pli_joueurs[i];
        initial_trick.cards[i] = pli_cartes[i];
    }

    State root_state;
    root_state.trick = initial_trick;
    root_state.leader = premier;
    root_state.player = joueur_actif;
    root_state.attacking_team = camp_att;
    root_state.contract_value = val_contrat;
    root_state.points_attack = pts_cumules_att;
    root_state.tricks_attack = plis_cumules_att;
    root_state.capot = est_capot != 0;

    const uint32_t* first_world = mondes_mains;
    uint32_t occupied = trick_mask(initial_trick);
    for (int player = 0; player < 4; ++player) {
        root_state.hands[player] = first_world[player];
        if (occupied & root_state.hands[player]) return -1;
        occupied |= root_state.hands[player];
    }
    for (int world_index = 0; world_index < nb_mondes; ++world_index) {
        const uint32_t* world = mondes_mains + world_index * 4;
        uint32_t world_occupied = trick_mask(initial_trick);
        for (int player = 0; player < 4; ++player) {
            if (world_occupied & world[player]) return -1;
            world_occupied |= world[player];
        }
        if (world[joueur_actif] != root_state.hands[joueur_actif]) return -1;
    }
    const int initial_hand_cards = count_cards(root_state.hands);
    const int completed_card_count = 32 - initial_hand_cards - pli_len;
    if (completed_card_count < 0 || completed_card_count % 4 != 0) return -1;
    const int completed_tricks = completed_card_count / 4;
    if (plis_cumules_att < 0 || plis_cumules_att > completed_tricks) return -1;
    const int points_left = sum_points_in_hands(root_state.hands, atout) +
                            sum_trick_points(initial_trick, atout);
    const int completed_points = kTotalCardPoints - points_left;
    if (pts_cumules_att < 0 || pts_cumules_att > completed_points) return -1;
    root_state.points_team[camp_att] = pts_cumules_att;
    root_state.points_team[1 - camp_att] = completed_points - pts_cumules_att;
    root_state.tricks_team[camp_att] = plis_cumules_att;
    root_state.tricks_team[1 - camp_att] = completed_tricks - plis_cumules_att;

    const MoveList root_moves =
        moves_from_mask(legal_moves(root_state, rules, joueur_actif));
    if (root_moves.size == 0) return -1;
    *out_nb_coups = root_moves.size;
    for (int i = 0; i < root_moves.size; ++i) {
        out_coups[i] = root_moves.cards[i];
        out_visites[i] = 0;
        out_valeurs[i] = 0.0;
    }

    std::vector<Node> nodes;
    nodes.reserve(static_cast<std::size_t>(nb_iterations) * 32u + 1u);
    nodes.emplace_back();
    nodes[0].player = joueur_actif;
    std::vector<int> path;
    path.reserve(34);
    uint64_t rng_state = seed ? seed : 0x243f6a8885a308d3ULL;

    for (int iteration = 0; iteration < nb_iterations; ++iteration) {
        const int world_index = iteration % nb_mondes;
        const uint32_t* world = mondes_mains + world_index * 4;
        State state = root_state;
        for (int player = 0; player < 4; ++player) state.hands[player] = world[player];
        state.belote_attack =
            belote_att_par_monde[world_index] != 0;

        const int remaining_points =
            sum_points_in_hands(state.hands, atout) +
            sum_trick_points(state.trick, atout);
        const int world_completed_points = kTotalCardPoints - remaining_points;
        state.points_team[camp_att] = pts_cumules_att;
        state.points_team[1 - camp_att] =
            world_completed_points - pts_cumules_att;

        path.clear();
        path.push_back(0);
        int node = 0;

        while (count_cards(state.hands) > 0) {
            const uint32_t legal_mask = legal_moves(state, rules, state.player);
            const MoveList legal = moves_from_mask(legal_mask);
            if (legal.size == 0) break;

            int unexpanded[8];
            int unexpanded_count = 0;
            for (int i = 0; i < legal.size; ++i) {
                const int child = find_child(nodes, node, legal.cards[i]);
                if (child < 0) {
                    unexpanded[unexpanded_count++] = legal.cards[i];
                } else {
                    ++nodes[child].avail_count;
                }
            }

            int selected_child = -1;
            int selected_move = -1;
            if (unexpanded_count > 0) {
                selected_move =
                    unexpanded[splitmix64(rng_state) % unexpanded_count];
                selected_child = static_cast<int>(nodes.size());
                Node child;
                child.parent = node;
                child.move = selected_move;
                child.player = state.player;
                child.avail_count = 1;
                child.next_sibling = nodes[node].first_child;
                nodes.push_back(child);
                nodes[node].first_child = selected_child;
                play_card(state, selected_move, rules);
                path.push_back(selected_child);
                node = selected_child;
                break;
            }

            double best_uct = -std::numeric_limits<double>::infinity();
            for (int i = 0; i < legal.size; ++i) {
                const int move = legal.cards[i];
                const int child = find_child(nodes, node, move);
                if (child < 0 || nodes[child].visits == 0) continue;
                const double visits = static_cast<double>(nodes[child].visits);
                const double availability =
                    std::max(1.0, static_cast<double>(nodes[child].avail_count));
                const double uct =
                    nodes[child].reward_sum / visits +
                    c_uct * std::sqrt(std::log(availability) / visits);
                if (uct > best_uct) {
                    best_uct = uct;
                    selected_child = child;
                    selected_move = move;
                }
            }
            if (selected_child < 0) break;
            play_card(state, selected_move, rules);
            path.push_back(selected_child);
            node = selected_child;
        }

        while (count_cards(state.hands) > 0) {
            const MoveList legal =
                moves_from_mask(legal_moves(state, rules, state.player));
            if (legal.size == 0) break;
            const int move = tactical_playout_move(state, legal, rules);
            play_card(state, move, rules);
        }

        const double reward = terminal_reward(
            state, val_contrat, est_capot != 0,
            belote_att_par_monde[world_index] != 0, points_belote, camp_att);
        for (int index : path) {
            ++nodes[index].visits;
            nodes[index].reward_sum +=
                (nodes[index].player & 1) == 0 ? reward : -reward;
        }
    }

    int best_card = root_moves.cards[0];
    uint32_t best_visits = 0;
    double best_value = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < root_moves.size; ++i) {
        const int card = root_moves.cards[i];
        const int child = find_child(nodes, 0, card);
        if (child < 0) continue;
        const uint32_t visits = nodes[child].visits;
        const double value =
            visits ? nodes[child].reward_sum / visits : 0.0;
        out_visites[i] = static_cast<int>(visits);
        out_valeurs[i] = value;
        if (visits > best_visits ||
            (visits == best_visits && value > best_value)) {
            best_card = card;
            best_visits = visits;
            best_value = value;
        }
    }
    return best_card;
}
