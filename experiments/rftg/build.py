#!/usr/bin/env python3
"""Compile the training and evaluation harness of the second-game experiment
from the pinned upstream sources that STEP 5 downloaded (experiments5/vendor).

Two programs are built from the same sources:
  build/rftg_train  data directory without network files: the AI creates new
                    networks and carries out its initial training
  build/rftg_eval   data directory with the networks of the engine
"""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor" / "rftg"
COMMIT = "eedc94a6ae2b5b582d7989d9df74b6d4fd881d47"
ACCESSORS = r'''
/* Added only in the generated build copy: access to the static networks. */
#include <stdint.h>
static net r2_eval_slot[2], r2_role_slot[2];
static int r2_current;

uint64_t r2_weights_hash(void) {
    net *nets[2] = {&eval, &role};
    uint64_t h = UINT64_C(14695981039346656037);
    for (int n = 0; n < 2; n++) {
        net *a = nets[n];
        for (int layer = 0; layer < 2; layer++) {
            int rows = layer ? a->num_hidden + 1 : a->num_inputs + 1;
            int cols = layer ? a->num_output : a->num_hidden;
            double **w = layer ? a->output_weight : a->hidden_weight;
            for (int i = 0; i < rows; i++) {
                const unsigned char *p = (const unsigned char *)w[i];
                for (size_t j = 0; j < cols * sizeof(double); j++) {
                    h ^= p[j]; h *= UINT64_C(1099511628211);
                }
            }
        }
    }
    return h;
}

void r2_use(int slot) {
    if (slot == r2_current) return;
    r2_eval_slot[r2_current] = eval; r2_role_slot[r2_current] = role;
    eval = r2_eval_slot[slot]; role = r2_role_slot[slot];
    r2_current = slot;
    clear_eval_cache();
    clear_opp_place_cache();
}

int r2_new_slot(game *g, int slot, const char *e, const char *r, double factor) {
    r2_eval_slot[r2_current] = eval; r2_role_slot[r2_current] = role;
    memset(&eval, 0, sizeof(net)); memset(&role, 0, sizeof(net));
    setup_nets(g);
    eval.alpha = 0.0001 * factor; role.alpha = 0.0005 * factor;
    r2_current = slot;
    clear_eval_cache();
    clear_opp_place_cache();
    if (load_net(&eval, (char *)e)) return -1;
    if (load_net(&role, (char *)r)) return -2;
    return 0;
}

void r2_save(const char *e, const char *r) {
    save_net(&eval, (char *)e);
    save_net(&role, (char *)r);
}
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    step5 = json.loads((HERE / "upstream_manifest.json").read_text())
    assert step5["commit"] == COMMIT
    for name, digest in step5["upstream_sha256"].items():
        assert sha(VENDOR / name) == digest, name
    build = HERE / "build"
    (build / "data_train").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(VENDOR / "cards.txt", build / "data_train" / "cards.txt")
    assert not (build / "data_train" / "network").exists()
    augmented = build / "ai_lab.c"
    augmented.write_text((VENDOR / "ai.c").read_text() + ACCESSORS)
    out = {"upstream_url": step5["upstream_url"], "commit": COMMIT,
           "upstream_sha256": step5["upstream_sha256"],
           "harness_sha256": sha(HERE / "rftg_lab.c"), "builder_sha256": sha(__file__),
           "generated_ai_sha256": sha(augmented), "programs": {}}
    for name, data in (("rftg_train", build / "data_train"), ("rftg_eval", VENDOR)):
        command = ["gcc", "-O2", "-std=gnu99", "-Wall", "-I", str(VENDOR),
                   f'-DRFTGDIR="{data}"', str(VENDOR / "engine.c"), str(VENDOR / "init.c"),
                   str(augmented), str(VENDOR / "net.c"), str(HERE / "rftg_lab.c"),
                   "-lm", "-o", str(build / name)]
        done = subprocess.run(command, capture_output=True, text=True)
        (build / f"{name}.compiler.log").write_text(done.stdout + done.stderr)
        done.check_returncode()
        out["programs"][name] = {"sha256": sha(build / name), "command": command}
    out["compiler"] = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    (HERE / "build_manifest.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v["sha256"][:12] for k, v in out["programs"].items()}))


if __name__ == "__main__":
    main()
