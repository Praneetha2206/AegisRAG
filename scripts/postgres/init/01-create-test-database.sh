#!/bin/sh
# Runs once, when the PostgreSQL data volume is first initialised.
# Creates the separate database used only by the integration tests, so tests
# can never touch the development database.
set -eu

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres <<EOSQL
CREATE DATABASE "${POSTGRES_TEST_DB}" OWNER "${POSTGRES_USER}";
EOSQL
