/**
 * migrate.ts — Standalone Drizzle migration runner.
 * Run with: bun src/db/migrate.ts
 */
import { drizzle } from 'drizzle-orm/bun-sqlite';
import { Database } from 'bun:sqlite';
import { migrate } from 'drizzle-orm/bun-sqlite/migrator';
import * as schema from './schema';
import { dirname, resolve } from 'path';
import { mkdirSync, existsSync } from 'fs';

// Resolve paths
const dbPath = process.env.DATABASE_URL?.replace('sqlite://', '') ?? './db/emr.db';
const dbDir = resolve(dirname(dbPath));

// Ensure db directory exists
if (!existsSync(dbDir)) {
  mkdirSync(dbDir, { recursive: true });
}

function runMigrations() {
  const sqlite = new Database(dbPath);
  const db = drizzle(sqlite, { schema });

  console.log(`[migrate] Running migrations on: ${dbPath}`);
  console.log(`[migrate] Migrations folder: ./drizzle`);

  // Drizzle's `migrate` is typed as `void`; it performs I/O synchronously under Bun.
  migrate(db, { migrationsFolder: './drizzle' });

  console.log('[migrate] Done.');
  sqlite.close();
}

try {
  runMigrations();
} catch (err: unknown) {
  console.error('[migrate] Error:', err);
  process.exit(1);
}
