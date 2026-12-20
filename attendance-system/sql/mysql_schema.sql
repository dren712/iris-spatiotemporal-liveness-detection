-- MySQL Community Edition Schema for AI Based Face Vote Detection System
-- Supports Students Master, Face & Iris Templates, Classes/Subjects,
-- Attendance Records, Fake Attempt Logs, Users (Admin/Teacher),
-- Biometric Fingerprint Machine Logs, and System Settings.

CREATE DATABASE IF NOT EXISTS face_vote_attendance
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE face_vote_attendance;

CREATE TABLE IF NOT EXISTS users (
  id INT AUTO_INCREMENT PRIMARY KEY,
  username VARCHAR(64) NOT NULL UNIQUE,
  full_name VARCHAR(120) NOT NULL,
  role ENUM('admin', 'teacher') NOT NULL DEFAULT 'teacher',
  password_hash VARCHAR(255) NOT NULL,
  is_active TINYINT(1) NOT NULL DEFAULT 1,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS classes_subjects (
  id INT AUTO_INCREMENT PRIMARY KEY,
  code VARCHAR(32) NOT NULL UNIQUE,
  name VARCHAR(120) NOT NULL,
  department VARCHAR(120) NOT NULL DEFAULT 'Computer Engineering',
  semester VARCHAR(32) NOT NULL DEFAULT 'Odd Sem 2026-2027',
  teacher_name VARCHAR(120) DEFAULT 'Prof. M.S. Malkar',
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS students_master (
  id INT AUTO_INCREMENT PRIMARY KEY,
  roll_no VARCHAR(32) NOT NULL UNIQUE,
  full_name VARCHAR(120) NOT NULL,
  department VARCHAR(120) NOT NULL DEFAULT 'Computer Engineering',
  semester VARCHAR(32) NOT NULL DEFAULT 'Final Year',
  email VARCHAR(160) NULL,
  qr_token VARCHAR(128) NOT NULL UNIQUE,
  photo_path VARCHAR(255) NULL,
  fingerprint_enrolled TINYINT(1) NOT NULL DEFAULT 0,
  fingerprint_template_id VARCHAR(64) NULL,
  is_active TINYINT(1) NOT NULL DEFAULT 1,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS face_iris_templates (
  id INT AUTO_INCREMENT PRIMARY KEY,
  student_id INT NOT NULL UNIQUE,
  face_embedding_json LONGTEXT NOT NULL,
  iris_reference_meta TEXT NULL,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  CONSTRAINT fk_template_student FOREIGN KEY (student_id)
    REFERENCES students_master(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS attendance_records (
  id INT AUTO_INCREMENT PRIMARY KEY,
  student_id INT NOT NULL,
  class_id INT NOT NULL,
  marked_date DATE NOT NULL,
  marked_time TIME NOT NULL,
  verification_method ENUM('face_iris', 'fingerprint', 'manual') NOT NULL DEFAULT 'face_iris',
  face_match_score DOUBLE NOT NULL DEFAULT 0.0,
  liveness_score DOUBLE NOT NULL DEFAULT 0.0,
  liveness_label VARCHAR(32) NOT NULL DEFAULT 'Real',
  status ENUM('Present', 'Late') NOT NULL DEFAULT 'Present',
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_att_student FOREIGN KEY (student_id) REFERENCES students_master(id) ON DELETE CASCADE,
  CONSTRAINT fk_att_class FOREIGN KEY (class_id) REFERENCES classes_subjects(id) ON DELETE CASCADE,
  INDEX idx_att_date (marked_date),
  INDEX idx_att_student_class_date (student_id, class_id, marked_date)
);

CREATE TABLE IF NOT EXISTS fake_attempt_logs (
  id INT AUTO_INCREMENT PRIMARY KEY,
  claimed_roll_no VARCHAR(32) NOT NULL,
  student_id INT NULL,
  class_id INT NULL,
  reason ENUM('Photo', 'Screen Replay', 'Video', 'Identity Mismatch', 'No Face Detected') NOT NULL,
  face_match_score DOUBLE NOT NULL DEFAULT 0.0,
  liveness_score DOUBLE NOT NULL DEFAULT 0.0,
  details TEXT NULL,
  evidence_image_path VARCHAR(255) NULL,
  attempted_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_fake_student FOREIGN KEY (student_id) REFERENCES students_master(id) ON DELETE SET NULL,
  CONSTRAINT fk_fake_class FOREIGN KEY (class_id) REFERENCES classes_subjects(id) ON DELETE SET NULL,
  INDEX idx_fake_time (attempted_at)
);

CREATE TABLE IF NOT EXISTS fingerprint_device_logs (
  id INT AUTO_INCREMENT PRIMARY KEY,
  device_name VARCHAR(120) NOT NULL DEFAULT 'PC-Poly-FP-01 (USB/LAN)',
  student_id INT NULL,
  fingerprint_template_id VARCHAR(64) NOT NULL,
  action_type ENUM('enroll', 'attendance_sync') NOT NULL,
  status VARCHAR(32) NOT NULL DEFAULT 'Synced',
  synced_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_fp_student FOREIGN KEY (student_id) REFERENCES students_master(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS system_settings (
  setting_key VARCHAR(64) PRIMARY KEY,
  setting_value VARCHAR(255) NOT NULL,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);
