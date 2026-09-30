/* Training and evaluation harness for the second-game training experiment.
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * The engine and the AI of bnordli/rftg are compiled unchanged. build.py
 * appends accessor functions for the two static networks of ai.c. This file
 * wraps the decision functions of the AI:
 *   - a normal placement in a Develop or Settle phase can be replaced by
 *     "no placement" (the same intervention as rftg_controls.c of STEP 5);
 *   - in evaluation, the two players use different pairs of networks.
 * No transition of the engine and no search of the AI is changed.
 *
 *   rftg_lab train <condition> <seed> <games> <out_dir> <checkpoint_every>
 *   rftg_lab eval  <eval.net> <role.net> <first_seed> <n_seeds> <modes>
 * condition, modes: 0 none, 1 other-phase, 2 own-phase, 3 random-phase
 */
#include "rftg.h"
#include <assert.h>
#include <inttypes.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern uint64_t r2_weights_hash(void);
extern void r2_use(int slot);
extern int r2_new_slot(game *g, int slot, const char *e, const char *r, double factor);
extern void r2_save(const char *e, const char *r);

static int replacement;            /* 0 none, 1 other-phase, 2 own-phase, 3 random */
static int all_players;            /* training: both players; evaluation: focal */
static int two_nets;               /* evaluation: networks by player */
static uint64_t run_key, game_key;
static long calls[2], replaced[2], changed[2];      /* index: 0 own, 1 other */
static decisions wrapped;

void display_error(char *msg) { fprintf(stderr, "%s", msg); }
void message_add(game *g, char *msg) { (void)g; (void)msg; }
void message_add_formatted(game *g, char *msg, char *tag) { (void)g; (void)msg; (void)tag; }
int game_rand(game *g) { return simple_rand(&g->random_seed); }

static int is_focal(game *g, int who) { return !strcmp(g->p[who].name, "focal"); }
static void nets_of(game *g, int who) { if (two_nets) r2_use(is_focal(g, who) ? 1 : 0); }

static int keyed_half(int round, int action, int focal) {
    uint64_t x = run_key ^ (game_key * UINT64_C(0x9e3779b97f4a7c15))
                 ^ ((uint64_t)round << 40) ^ ((uint64_t)action << 56)
                 ^ ((uint64_t)focal << 32) ^ UINT64_C(20261005);
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    x ^= x >> 31;
    return (x >> 63) == 0;
}

static void choose(game *g, int who, int type, int list[], int *nl,
                   int special[], int *ns, int arg1, int arg2, int arg3) {
    int offset = g->p[who].choice_size;
    int focal = is_focal(g, who);
    int eligible = !g->simulation && (all_players || focal)
        && type == CHOICE_PLACE && arg2 == -1 && arg3 == 0
        && (g->cur_action == ACT_DEVELOP || g->cur_action == ACT_SETTLE);
    nets_of(g, who);
    /* the proposal of the AI is always obtained first */
    ai_func.make_choice(g, who, type, list, nl, special, ns, arg1, arg2, arg3);
    if (!eligible) return;
    assert(offset + 1 < g->p[who].choice_size);
    assert(g->p[who].choice_log[offset] == CHOICE_PLACE);
    int proposal = g->p[who].choice_log[offset + 1];
    int own = g->p[who].action[0] == g->cur_action;
    if (!own) assert(g->p[1 - who].action[0] == g->cur_action);
    int replace = (replacement == 1 && !own) || (replacement == 2 && own)
        || (replacement == 3 && keyed_half(g->round, g->cur_action, focal));
    calls[!own]++;
    if (replace) {
        g->p[who].choice_log[offset + 1] = -1;      /* legal: no placement */
        replaced[!own]++;
        if (proposal != -1) changed[!own]++;
    }
}

static void explore(game *g, int who, int draw, int keep, int discard_any) {
    nets_of(g, who);
    ai_func.explore_sample(g, who, draw, keep, discard_any);
}

static void over(game *g, int who) {
    nets_of(g, who);
    ai_func.game_over(g, who);
}

/* Plays one game. Returns 1 if the game ended by its rules. */
static int play(game *g, int limit) {
    init_game(g);
    begin_game(g);
    for (;;) {
        if (game_round(g)) continue;
        int done = g->vp_pool <= 0;
        for (int i = 0; i < 2; i++)
            done |= count_player_area(g, i, WHERE_ACTIVE) >= 12;
        if (done) return 1;
        if (g->round >= limit) return 0;
        g->game_over = 0;       /* the engine stops at 30 rounds; continue */
    }
}

static void setup(game *g, double factor) {
    memset(g, 0, sizeof(game));
    g->num_players = 2; g->expanded = 0; g->advanced = 0; g->promo = 0;
    g->camp = NULL;
    if (read_cards(NULL) < 0) exit(2);
    wrapped = ai_func;
    wrapped.make_choice = choose;
    wrapped.explore_sample = explore;
    wrapped.game_over = over;
    for (int i = 0; i < 2; i++) {
        g->p[i].control = &wrapped;
        g->p[i].control->init(g, i, factor);
        g->p[i].choice_log = calloc(65536, sizeof(int));
        assert(g->p[i].choice_log);
    }
}

static int train(int argc, char **argv) {
    if (argc != 7) return 2;
    replacement = atoi(argv[2]);
    unsigned int seed = (unsigned int)strtoul(argv[3], NULL, 10);
    long games = atol(argv[4]);
    const char *out = argv[5];
    long every = atol(argv[6]);
    char a[2048], b[2048], *names[2] = {"focal", "opponent"};
    assert(replacement >= 0 && replacement <= 3 && games > 0 && every > 0);
    all_players = 1; two_nets = 0;
    run_key = (uint64_t)seed << 8 | (uint64_t)replacement;
    srand(seed);                        /* initial weights and pre-training */
    game g;
    setup(&g, 1.0);
    g.random_seed = seed;
    snprintf(a, sizeof a, "%s/log.csv", out);
    FILE *log = fopen(a, "w");
    assert(log);
    fprintf(log, "games,natural,rounds,vp_winner,vp_loser,calls_own,calls_other,"
                 "replaced_own,replaced_other,changed_own,changed_other,elapsed_s\n");
    time_t start = time(NULL);
    long natural = 0, rounds = 0, vw = 0, vl = 0;
    for (long n = 1; n <= games; n++) {
        game_key = (uint64_t)n;
        for (int i = 0; i < 2; i++) {
            g.p[i].name = names[i];
            g.p[i].choice_size = g.p[i].choice_pos = 0;
        }
        natural += play(&g, 30);
        rounds += g.round;
        score_game(&g);
        declare_winner(&g);
        int hi = g.p[0].end_vp > g.p[1].end_vp ? g.p[0].end_vp : g.p[1].end_vp;
        int lo = g.p[0].end_vp > g.p[1].end_vp ? g.p[1].end_vp : g.p[0].end_vp;
        vw += hi; vl += lo;
        for (int i = 0; i < 2; i++) g.p[i].control->game_over(&g, i);
        if (n % every == 0 || n == games) {
            fprintf(log, "%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld\n", n, natural,
                    rounds, vw, vl, calls[0], calls[1], replaced[0], replaced[1],
                    changed[0], changed[1], (long)(time(NULL) - start));
            fflush(log);
            natural = rounds = vw = vl = 0;
            for (int k = 0; k < 2; k++) calls[k] = replaced[k] = changed[k] = 0;
            snprintf(a, sizeof a, "%s/ckpt_%08ld.eval.net", out, n);
            snprintf(b, sizeof b, "%s/ckpt_%08ld.role.net", out, n);
            r2_save(a, b);
        }
    }
    fclose(log);
    snprintf(a, sizeof a, "%s/final.eval.net", out);
    snprintf(b, sizeof b, "%s/final.role.net", out);
    r2_save(a, b);
    printf("{\"games\":%ld,\"weights\":\"%016" PRIx64 "\"}\n", games, r2_weights_hash());
    return 0;
}

static void one_game(game *g, unsigned int seed, int seat, int mode_id) {
    char *names[2];
    names[seat] = "focal"; names[1 - seat] = "opponent";
    for (int i = 0; i < 2; i++) {
        g->p[i].name = names[i];
        g->p[i].choice_size = g->p[i].choice_pos = 0;
    }
    replacement = mode_id;
    run_key = (uint64_t)seed << 8 | (uint64_t)mode_id;
    game_key = (uint64_t)seat;
    g->random_seed = seed;
    uint64_t before[2], after[2];
    for (int k = 0; k < 2; k++) { r2_use(k); before[k] = r2_weights_hash(); }
    int natural = play(g, 100);
    score_game(g);
    declare_winner(g);
    int focal = strcmp(g->p[0].name, "focal") ? 1 : 0;
    int tb[2];
    for (int i = 0; i < 2; i++)
        tb[i] = count_player_area(g, i, WHERE_HAND) + count_player_area(g, i, WHERE_GOOD);
    for (int i = 0; i < 2; i++) g->p[i].control->game_over(g, i);
    for (int k = 0; k < 2; k++) {
        r2_use(k); after[k] = r2_weights_hash();
        assert(before[k] == after[k]);      /* no network was trained */
    }
    printf("{\"seed\":%u,\"initial_focal\":%d,\"final_focal\":%d,\"mode_id\":%d,"
           "\"natural_terminal\":%s,\"rounds\":%d,\"vp\":[%d,%d],"
           "\"tie_breaker\":[%d,%d],\"winners\":[%d,%d],\"calls\":[%ld,%ld],"
           "\"replaced\":[%ld,%ld],\"changed\":[%ld,%ld],"
           "\"weights\":[\"%016" PRIx64 "\",\"%016" PRIx64 "\"]}\n",
           seed, seat, focal, mode_id, natural ? "true" : "false", g->round,
           g->p[0].end_vp, g->p[1].end_vp, tb[0], tb[1], g->p[0].winner, g->p[1].winner,
           calls[0], calls[1], replaced[0], replaced[1], changed[0], changed[1],
           before[0], before[1]);
    fflush(stdout);
}

static int evaluate(int argc, char **argv) {
    if (argc != 7) return 2;
    unsigned int first = (unsigned int)strtoul(argv[4], NULL, 10);
    int n_seeds = atoi(argv[5]);
    const char *modes = argv[6];
    all_players = 0; two_nets = 1;
    game g;
    setup(&g, 0.0);                     /* slot 0: networks of the engine */
    if (r2_new_slot(&g, 1, argv[2], argv[3], 0.0)) {
        fprintf(stderr, "cannot load %s or %s\n", argv[2], argv[3]);
        return 3;
    }
    /* every game runs in a child process, so that all games start from the
       same state of the program */
    for (int s = 0; s < n_seeds; s++)
        for (int seat = 0; seat < 2; seat++)
            for (const char *m = modes; *m; m++) {
                fflush(stdout);
                pid_t pid = fork();
                assert(pid >= 0);
                if (pid == 0) { one_game(&g, first + s, seat, *m - '0'); _exit(0); }
                int status = 0;
                waitpid(pid, &status, 0);
                if (!WIFEXITED(status) || WEXITSTATUS(status)) {
                    fprintf(stderr, "game failed: seed %u seat %d mode %c\n",
                            first + s, seat, *m);
                    return 4;
                }
            }
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "train")) return train(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "eval")) return evaluate(argc, argv);
    return 2;
}
