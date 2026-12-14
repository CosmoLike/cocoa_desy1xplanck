#!/bin/bash

if [ "${BASH_SOURCE[0]}" = "${0}" ]; then
  printf '%s\n' 'Source check_end_to_end.sh from Cocoa/.' >&2
  exit 1
fi

if [ -z "${ROOTDIR:-}" ]; then
  source start_cocoa.sh || return 1
fi
( source "${ROOTDIR:?}/installation_scripts/flags_check.sh" ) || return 1
(
  COVARIANCE_PROJECT="projects/desy1xplanck"
  CORE="external_modules/code/cosmolike_core/shared_test_units"
  source "${CORE:?}/covariance_check.sh" "$@"
)
