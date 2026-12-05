CREATE TABLE `config` (
	`key` text PRIMARY KEY NOT NULL,
	`value` text NOT NULL,
	`updated_at` integer
);
--> statement-breakpoint
CREATE TABLE `face_embeddings` (
	`id` text PRIMARY KEY NOT NULL,
	`patient_id` text NOT NULL,
	`embedding_vector` blob NOT NULL,
	`capture_quality` real DEFAULT 0,
	`created_at` integer,
	FOREIGN KEY (`patient_id`) REFERENCES `patients`(`id`) ON UPDATE no action ON DELETE cascade
);
--> statement-breakpoint
CREATE INDEX `embeddings_patient_id_idx` ON `face_embeddings` (`patient_id`);--> statement-breakpoint
CREATE TABLE `patients` (
	`id` text PRIMARY KEY NOT NULL,
	`full_name` text NOT NULL,
	`dob` text NOT NULL,
	`phone` text,
	`sex` text NOT NULL,
	`blood_type` text,
	`allergies` text,
	`consent_timestamp` integer NOT NULL,
	`status` text DEFAULT 'active' NOT NULL,
	`created_at` integer,
	`updated_at` integer
);
--> statement-breakpoint
CREATE INDEX `patients_status_idx` ON `patients` (`status`);--> statement-breakpoint
CREATE INDEX `patients_full_name_idx` ON `patients` (`full_name`);