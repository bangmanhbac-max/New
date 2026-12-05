CREATE TABLE IF NOT EXISTS `staff` (
	`id` text PRIMARY KEY NOT NULL,
	`full_name` text NOT NULL,
	`role` text NOT NULL,
	`department` text NOT NULL,
	`license_number` text,
	`status` text DEFAULT 'active' NOT NULL,
	`created_at` integer,
	`updated_at` integer
);
--> statement-breakpoint
CREATE INDEX IF NOT EXISTS `staff_status_idx` ON `staff` (`status`);--> statement-breakpoint
CREATE INDEX IF NOT EXISTS `staff_role_idx` ON `staff` (`role`);--> statement-breakpoint
CREATE TABLE IF NOT EXISTS `staff_embeddings` (
	`id` text PRIMARY KEY NOT NULL,
	`staff_id` text NOT NULL,
	`embedding_vector` blob NOT NULL,
	`capture_quality` real DEFAULT 0,
	`created_at` integer,
	FOREIGN KEY (`staff_id`) REFERENCES `staff`(`id`) ON UPDATE no action ON DELETE cascade
);
--> statement-breakpoint
CREATE INDEX IF NOT EXISTS `staff_embeddings_staff_id_idx` ON `staff_embeddings` (`staff_id`);--> statement-breakpoint
CREATE TABLE IF NOT EXISTS `audit_logs` (
	`id` text PRIMARY KEY NOT NULL,
	`staff_id` text,
	`staff_name` text,
	`action` text NOT NULL,
	`outcome` text NOT NULL,
	`detail` text,
	`created_at` integer
);
--> statement-breakpoint
CREATE INDEX IF NOT EXISTS `audit_logs_created_at_idx` ON `audit_logs` (`created_at`);
