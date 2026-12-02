#!/usr/bin/env bash
# Non-invasive bash wrapper for upstream MESA `do_one` (`test_suite_helpers`).
#
# When sourced immediately after `${MESA_DIR}/star/test_suite/test_suite_helpers`,
# renames `do_one` to `_mesa_orig_do_one` and snapshots each stage's `LOGS`
# outputs into `stage_logs/part_NN_<inlist>/` without modifying MESA sources,
# inlists, or numerical execution.

if declare -F do_one > /dev/null 2>&1 && ! declare -F _mesa_orig_do_one > /dev/null 2>&1; then
    eval "$(declare -f do_one | sed '1s/^do_one[[:space:]]*()/_mesa_orig_do_one()/')"
fi

_STAGE_LOGS_SEQ=${_STAGE_LOGS_SEQ:-0}

function do_one {
    local inlist_arg="${1:-}"
    local out_mod="${2:-}"
    local logs_arg="${3:-}"
    local stage_label="${inlist_arg:-inlist}"
    stage_label="${stage_label//[^A-Za-z0-9._-]/_}"

    _STAGE_LOGS_SEQ=$((_STAGE_LOGS_SEQ + 1))
    local part_dir
    part_dir=$(printf "stage_logs/part_%02d_%s" "$_STAGE_LOGS_SEQ" "$stage_label")

    _mesa_orig_do_one "$@"

    local src_logs="${logs_arg:-LOGS}"
    if [ -d "$src_logs" ]; then
        mkdir -p "$part_dir"
        for fname in history.data map_history.data binary_history.data work.data map.data LINA_period_growth.data; do
            if [ -f "$src_logs/$fname" ]; then
                cp -p "$src_logs/$fname" "$part_dir/$fname"
            fi
        done
        for lina in "$src_logs"/LINA_eigen*.data "$src_logs"/LINA_work*.data; do
            if [ -f "$lina" ]; then
                cp -p "$lina" "$part_dir/"
            fi
        done
        printf '%d\t%s\t%s\t%s\t%s\n' \
            "$_STAGE_LOGS_SEQ" \
            "${inlist_arg:-inlist}" \
            "${logs_arg:-LOGS}" \
            "${out_mod:--}" \
            "$part_dir" >> stage_logs/stages.raw.tsv
    fi
}
