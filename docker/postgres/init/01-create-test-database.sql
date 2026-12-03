-- Separate database for automated tests, so tests never touch real data.
-- Runs only when the PostgreSQL volume is first created.
CREATE DATABASE ab_store_test;
