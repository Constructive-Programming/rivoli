#!/usr/bin/env bash
# The determinism gate for GLM-5.3-Flash: tests/determinism-glm.sh with this member's snapshot and
# flags, A-vs-A at 100 and at 40 GiB, then the two budgets' ids held to each other: the memory knob
# trades speed, never text. The comparator, length floor, witness and exit codes are that script's.
#
#   green:      tests/determinism-glm53.sh [snapshot-dir] [ngen] [max-mem-GiB]
#   red-proof:  tests/determinism-glm53.sh --self-test   (deviceless)
#               tests/determinism-glm.sh --compare <a.ids> <b.ids>   (the cross-budget predicate)
#
# A given budget runs alone, with no cross-budget claim. EXPERT_COPY=<dir> (no spaces) runs every arm
# from that packed copy of the snapshot (`--expert-copy`).
set -euo pipefail

source "$(dirname "$0")/smoke-lib.sh"
source "$(dirname "$0")/scratch.sh"
DETERMINISM_IDS_DIR=$(scratch_dir determinism-glm53-budgets)
determinism_member determinism-glm53 /var/db/rivoli/glm-5.3-flash "100 40" "$@"
[ -z "${3:-}" ] || exit 0
"$(dirname "$0")/determinism-glm.sh" --compare "$DETERMINISM_IDS_DIR/100.ids" "$DETERMINISM_IDS_DIR/40.ids" || {
    echo "GATE RED (determinism-glm53): the 100 GiB and 40 GiB budgets gave different ids — see $DETERMINISM_IDS_DIR" >&2
    exit 1
}
echo "GREEN: identical ids at 100 and 40 GiB."
