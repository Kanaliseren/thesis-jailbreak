#!/usr/bin/env bash

src_python_dir() {
  : "${PROJECT_ROOT:?Set PROJECT_ROOT before sourcing run_python_from_src.sh}"
  local project_src="$PROJECT_ROOT/src"
  if [[ ! -d "$project_src/thesis_jailbreak" ]]; then
    echo "Expected source package missing at $project_src/thesis_jailbreak" >&2
    return 1
  fi
  printf '%s\n' "$project_src"
}

enter_src_python_dir() {
  local project_src
  project_src="$(src_python_dir)"
  export PYTHONPATH="$project_src${PYTHONPATH:+:$PYTHONPATH}"
  cd "$project_src"
}

run_src_python() {
  : "${PYTHON_BIN:?Set PYTHON_BIN before calling run_src_python}"
  local project_src
  project_src="$(src_python_dir)"
  (
    export PYTHONPATH="$project_src${PYTHONPATH:+:$PYTHONPATH}"
    cd "$project_src"
    "$PYTHON_BIN" "$@"
  )
}
