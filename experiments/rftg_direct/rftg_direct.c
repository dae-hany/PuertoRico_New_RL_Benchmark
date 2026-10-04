/* Conditional, fixed-policy, single-phase opportunity measurements.
 * SPDX-License-Identifier: GPL-2.0-or-later
 * Includes the unchanged released harness; its training entry point is not used.
 */
#define main original_rftg_main
#include "../rftg/rftg_lab.c"
#undef main

static int branch, branch_mode, branch_replica, branch_action;
static int source_seat, target_round, original_action, opponent_action;
static int target_requests, interventions, changed_interventions, proposal_card;
static int validate_mode, reverse_order, collect_states = 1;
static int action_offset[2];
static unsigned int source_seed;
static uint64_t trace_hash = UINT64_C(14695981039346656037), snapshot_trace;
static unsigned int snapshot_rng;

static void hash_int(int value) {
    uint32_t x = (uint32_t)value;
    for (int i = 0; i < 4; i++) {
        trace_hash ^= (x >> (8 * i)) & 255;
        trace_hash *= UINT64_C(1099511628211);
    }
}

static void direct_choose(game *g, int who, int type, int list[], int *nl,
                          int special[], int *ns, int arg1, int arg2, int arg3) {
    int offset = g->p[who].choice_size;
    choose(g, who, type, list, nl, special, ns, arg1, arg2, arg3);
    if (g->simulation) return;
    if (type == CHOICE_ACTION) action_offset[who] = offset;
    int eligible = branch && g->round == target_round && g->cur_action == branch_action
        && !is_focal(g, who) && type == CHOICE_PLACE && arg2 == -1 && arg3 == 0;
    if (eligible) {
        assert(g->p[who].choice_log[offset] == CHOICE_PLACE);
        target_requests++;
        assert(target_requests <= 1);
        proposal_card = g->p[who].choice_log[offset + 1];
        /* A jointly selected phase is a no-intervention control. */
        if (branch_mode == 1 && opponent_action != branch_action) {
            assert(g->p[who].action[0] != branch_action);
            assert(g->p[1 - who].action[0] == branch_action);
            g->p[who].choice_log[offset + 1] = -1;
            interventions++;
            changed_interventions += proposal_card != -1;
        }
    }
    hash_int(who);
    for (int k = offset; k < g->p[who].choice_size; k++) hash_int(g->p[who].choice_log[k]);
}

/* Called once after both simultaneous choices have been obtained and extracted,
 * immediately before note_actions in the real engine round. fork preserves the
 * whole process (state, choice buffers, caches and RNGs), including this stack.
 * A child returns into the same unmodified phase loop and normal continuation.
 */
void r3_after_actions(game *g) {
    if (g->simulation || branch || !collect_states) return;
    if (g->round != 3 && g->round != 6 && g->round != 9 && g->round != 12) return;
    assert(g->num_players == 2 && !g->expanded && !g->advanced);
    int focal = is_focal(g, 0) ? 0 : 1;
    int original = g->p[focal].action[0], opponent = g->p[1-focal].action[0];
    for (int i = 0; i < MAX_ACTION; i++) assert(g->action_selected[i] == 0);
    printf("{\"kind\":\"state\",\"seed\":%u,\"initial_focal\":%d,\"round\":%d,"
           "\"original_action\":%d,\"opponent_action\":%d,\"rng\":%u,\"trace\":\"%016" PRIx64 "\"}\n",
           source_seed, source_seat, g->round, original, opponent, g->random_seed, trace_hash);
    fflush(stdout);
    /* Two candidate phases, plus original-choice and repeated-S controls. */
    int actions[7] = {ACT_DEVELOP, ACT_DEVELOP, ACT_SETTLE, ACT_SETTLE, original, ACT_DEVELOP, ACT_SETTLE};
    int modes[7] = {0,1,0,1,0,0,0};
    int replicas[7] = {0,0,0,0,2,1,1};
    int count = validate_mode ? 7 : 4;
    for (int index = 0; index < count; index++) {
        int c = reverse_order ? count - 1 - index : index;
        fflush(stdout);
        pid_t child = fork();
        assert(child >= 0);
        if (child == 0) {
            branch = 1; branch_mode = modes[c]; branch_replica = replicas[c];
            branch_action = actions[c]; target_round = g->round;
            original_action = original; opponent_action = opponent;
            target_requests = interventions = changed_interventions = 0;
            proposal_card = -999;
            snapshot_trace = trace_hash; snapshot_rng = g->random_seed;
            int o = action_offset[focal];
            assert(g->p[focal].choice_log[o] == CHOICE_ACTION);
            assert(g->p[focal].choice_log[o + 2] == 2);
            assert(g->p[focal].choice_log[o + 3] == original);
            assert(g->p[focal].action[1] == -1);
            g->p[focal].action[0] = branch_action;
            g->p[focal].choice_log[o + 3] = branch_action;
            return;
        }
        int status = 0;
        assert(waitpid(child, &status, 0) == child);
        if (!WIFEXITED(status) || WEXITSTATUS(status)) {
            fprintf(stderr, "branch failed: seed=%u round=%d case=%d\n", source_seed, g->round, c);
            exit(9);
        }
    }
}

static void source_game(game *g, unsigned int seed, int seat) {
    source_seed = seed; source_seat = seat;
    char *names[2]; names[seat] = "focal"; names[1-seat] = "opponent";
    for (int i = 0; i < 2; i++) {
        g->p[i].name = names[i]; g->p[i].choice_size = g->p[i].choice_pos = 0;
    }
    g->random_seed = seed;
    uint64_t before[2];
    for (int k = 0; k < 2; k++) { r2_use(k); before[k] = r2_weights_hash(); }
    int natural = play(g, 100);
    score_game(g); declare_winner(g);
    int focal = is_focal(g, 0) ? 0 : 1;
    int tb[2];
    for (int k = 0; k < 2; k++) {
        tb[k] = count_player_area(g, k, WHERE_HAND) + count_player_area(g, k, WHERE_GOOD);
        g->p[k].control->game_over(g, k);
    }
    for (int k = 0; k < 2; k++) { r2_use(k); assert(before[k] == r2_weights_hash()); }
    if (branch) {
        printf("{\"kind\":\"branch\",\"seed\":%u,\"initial_focal\":%d,\"round\":%d,"
               "\"action\":%d,\"mode\":%d,\"replica\":%d,\"original_action\":%d,\"opponent_action\":%d,"
               "\"snapshot_rng\":%u,\"snapshot_trace\":\"%016" PRIx64 "\","
               "\"requests\":%d,\"interventions\":%d,\"changed\":%d,\"proposal\":%d,"
               "\"natural_terminal\":%s,\"terminal_round\":%d,\"focal\":%d,\"win\":%d,"
               "\"vp\":[%d,%d],\"tie_breaker\":[%d,%d],\"winners\":[%d,%d],"
               "\"trace\":\"%016" PRIx64 "\",\"final_rng\":%u,\"weights\":[\"%016" PRIx64 "\",\"%016" PRIx64 "\"]}\n",
               seed,seat,target_round,branch_action,branch_mode,branch_replica,original_action,opponent_action,
               snapshot_rng,snapshot_trace,target_requests,interventions,changed_interventions,proposal_card,
               natural ? "true":"false",g->round,focal,g->p[focal].winner,
               g->p[0].end_vp,g->p[1].end_vp,tb[0],tb[1],g->p[0].winner,g->p[1].winner,
               trace_hash,g->random_seed,before[0],before[1]);
    } else {
        printf("{\"kind\":\"source\",\"seed\":%u,\"initial_focal\":%d,\"final_focal\":%d,\"mode_id\":0,"
               "\"natural_terminal\":%s,\"rounds\":%d,\"vp\":[%d,%d],\"tie_breaker\":[%d,%d],"
               "\"winners\":[%d,%d],\"calls\":[%ld,%ld],\"replaced\":[%ld,%ld],\"changed\":[%ld,%ld],"
               "\"trace\":\"%016" PRIx64 "\",\"final_rng\":%u,\"weights\":[\"%016" PRIx64 "\",\"%016" PRIx64 "\"]}\n",
               seed,seat,focal,natural?"true":"false",g->round,g->p[0].end_vp,g->p[1].end_vp,tb[0],tb[1],
               g->p[0].winner,g->p[1].winner,calls[0],calls[1],replaced[0],replaced[1],changed[0],changed[1],
               trace_hash,g->random_seed,before[0],before[1]);
    }
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc != 7) { fprintf(stderr,"usage: direct FIRST N SEAT(-1=alternating) VALIDATE REVERSE COLLECT\n"); return 2; }
    unsigned int first = (unsigned int)strtoul(argv[1],NULL,10);
    int n = atoi(argv[2]), requested_seat = atoi(argv[3]);
    validate_mode = atoi(argv[4]); reverse_order = atoi(argv[5]); collect_states = atoi(argv[6]);
    assert(n > 0 && requested_seat >= -1 && requested_seat <= 1);
    all_players = 0; two_nets = 1; replacement = 0;
    game g; setup(&g,0.0);
    char e[2048],r[2048];
    snprintf(e,sizeof e,"%s/network/rftg.eval.0.2.net",RFTGDIR);
    snprintf(r,sizeof r,"%s/network/rftg.role.0.2.net",RFTGDIR);
    assert(r2_new_slot(&g,1,e,r,0.0) == 0);
    wrapped.make_choice = direct_choose;
    for (int i = 0; i < n; i++) {
        fflush(stdout); pid_t child = fork(); assert(child >= 0);
        if (child == 0) { source_game(&g,first+i,requested_seat < 0 ? ((first+i)&1) : requested_seat); _exit(0); }
        int status=0; assert(waitpid(child,&status,0) == child);
        if (!WIFEXITED(status) || WEXITSTATUS(status)) return 10;
    }
    return 0;
}
