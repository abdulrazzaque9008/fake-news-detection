-- =====================================================================
--  MGM University - Institute of Information and Communication Technology
--  TY IT, Semester II | Database Management Systems (ITY23PCL303) | CA 4
--  Assignment : Normalization of Tables and Execution of SQL Queries
--  Database   : college_enrollment_db (Student Course Enrollment System)
--  Tool       : MySQL Workbench (MySQL 8.0 or later)
--
--  NOTE: The official CA 4 PDF does not contain the unnormalized table.
--  The Student Course Enrollment data used here is a SAMPLE dataset
--  created for demonstration. Replace it if your teacher gives a table.
--
--  HOW TO RUN: Open a new SQL tab in MySQL Workbench, paste this whole
--  file, and run Sections 1-5 with the lightning-bolt button (Execute
--  All). Then run each query in Sections 6-8 one at a time using the
--  "Execute current statement" button (lightning bolt with cursor) and
--  take a screenshot of each result.
-- =====================================================================


-- =====================================================================
-- SECTION 1 : CREATE AND SELECT THE DATABASE
-- (DROP ... IF EXISTS lets you re-run the whole script from the start.
--  It deletes only this assignment database and its old data.)
-- =====================================================================
DROP DATABASE IF EXISTS college_enrollment_db;
CREATE DATABASE college_enrollment_db;
USE college_enrollment_db;


-- =====================================================================
-- SECTION 2 : CREATE THE FINAL 3NF TABLES
-- Parent tables are created before child tables so that every
-- FOREIGN KEY refers to a table that already exists.
-- =====================================================================

-- 2.1 DEPARTMENT : Dept_ID -> Dept_Name
CREATE TABLE department (
    dept_id     CHAR(3)      NOT NULL,
    dept_name   VARCHAR(50)  NOT NULL,
    CONSTRAINT pk_department PRIMARY KEY (dept_id),
    CONSTRAINT uq_department_name UNIQUE (dept_name)
) ENGINE = InnoDB;

-- 2.2 FACULTY : Faculty_ID -> Faculty_Name
CREATE TABLE faculty (
    faculty_id    CHAR(3)      NOT NULL,
    faculty_name  VARCHAR(50)  NOT NULL,
    CONSTRAINT pk_faculty PRIMARY KEY (faculty_id)
) ENGINE = InnoDB;

-- 2.3 STUDENT : Student_ID -> Student_Name, City, Dept_ID
CREATE TABLE student (
    student_id    CHAR(4)      NOT NULL,
    student_name  VARCHAR(50)  NOT NULL,
    city          VARCHAR(40)  NOT NULL,
    dept_id       CHAR(3)      NOT NULL,
    CONSTRAINT pk_student PRIMARY KEY (student_id),
    CONSTRAINT fk_student_department FOREIGN KEY (dept_id)
        REFERENCES department (dept_id)
        ON UPDATE CASCADE ON DELETE RESTRICT
) ENGINE = InnoDB;

-- 2.4 COURSE : Course_ID -> Course_Name, Credits, Faculty_ID
CREATE TABLE course (
    course_id    CHAR(4)      NOT NULL,
    course_name  VARCHAR(50)  NOT NULL,
    credits      INT          NOT NULL,
    faculty_id   CHAR(3)      NOT NULL,
    CONSTRAINT pk_course PRIMARY KEY (course_id),
    CONSTRAINT uq_course_name UNIQUE (course_name),
    CONSTRAINT chk_course_credits CHECK (credits BETWEEN 1 AND 6),
    CONSTRAINT fk_course_faculty FOREIGN KEY (faculty_id)
        REFERENCES faculty (faculty_id)
        ON UPDATE CASCADE ON DELETE RESTRICT
) ENGINE = InnoDB;

-- 2.5 ENROLLMENT : (Student_ID, Course_ID) -> Marks
CREATE TABLE enrollment (
    student_id  CHAR(4)  NOT NULL,
    course_id   CHAR(4)  NOT NULL,
    marks       INT      NOT NULL,
    CONSTRAINT pk_enrollment PRIMARY KEY (student_id, course_id),
    CONSTRAINT chk_enrollment_marks CHECK (marks BETWEEN 0 AND 100),
    CONSTRAINT fk_enrollment_student FOREIGN KEY (student_id)
        REFERENCES student (student_id)
        ON UPDATE CASCADE ON DELETE RESTRICT,
    CONSTRAINT fk_enrollment_course FOREIGN KEY (course_id)
        REFERENCES course (course_id)
        ON UPDATE CASCADE ON DELETE RESTRICT
) ENGINE = InnoDB;

SHOW TABLES;


-- =====================================================================
-- SECTION 3 : INSERT SAMPLE RECORDS
-- Order: department -> faculty -> student -> course -> enrollment
-- (a child row can be inserted only after its parent row exists)
-- =====================================================================
INSERT INTO department (dept_id, dept_name) VALUES
    ('D01', 'Information Technology'),
    ('D02', 'Computer Science'),
    ('D03', 'Data Science');

INSERT INTO faculty (faculty_id, faculty_name) VALUES
    ('F01', 'Prof. Meera Iyer'),
    ('F02', 'Prof. Sanjay Rao'),
    ('F03', 'Prof. Kavita Nair'),
    ('F04', 'Prof. Arjun Mehta');

INSERT INTO student (student_id, student_name, city, dept_id) VALUES
    ('S101', 'Aarav Patil',    'Pune',                     'D01'),
    ('S102', 'Sneha Deshmukh', 'Nashik',                   'D01'),
    ('S103', 'Rohan Jadhav',   'Jalna',                    'D02'),
    ('S104', 'Priya Kulkarni', 'Pune',                     'D02'),
    ('S105', 'Imran Shaikh',   'Chhatrapati Sambhajinagar','D03'),
    ('S106', 'Neha Joshi',     'Nashik',                   'D01');

INSERT INTO course (course_id, course_name, credits, faculty_id) VALUES
    ('C101', 'Database Management Systems', 4, 'F01'),
    ('C102', 'Operating Systems',           3, 'F02'),
    ('C103', 'Computer Networks',           3, 'F03'),
    ('C104', 'Python Programming',          2, 'F01'),
    ('C105', 'Machine Learning',            4, 'F04');

INSERT INTO enrollment (student_id, course_id, marks) VALUES
    ('S101', 'C101', 85), ('S101', 'C102', 72), ('S101', 'C104', 90),
    ('S102', 'C101', 78), ('S102', 'C103', 65), ('S102', 'C104', 88),
    ('S103', 'C101', 92), ('S103', 'C102', 81), ('S103', 'C103', 74),
    ('S104', 'C102', 58), ('S104', 'C105', 79),
    ('S105', 'C101', 67), ('S105', 'C105', 95),
    ('S106', 'C103', 70), ('S106', 'C104', 83);


-- =====================================================================
-- SECTION 4 : DISPLAY EVERY TABLE AND SHOW THE RELATIONSHIPS
-- =====================================================================
-- (ORDER BY the primary key shows the rows in ID order)
SELECT * FROM department ORDER BY dept_id;
SELECT * FROM faculty    ORDER BY faculty_id;
SELECT * FROM student    ORDER BY student_id;
SELECT * FROM course     ORDER BY course_id;
SELECT * FROM enrollment ORDER BY student_id, course_id;

-- 4.1 JOIN: student with department name (student.dept_id -> department)
SELECT s.student_id, s.student_name, s.city, d.dept_name
FROM student AS s
INNER JOIN department AS d ON s.dept_id = d.dept_id
ORDER BY s.student_id;

-- 4.2 JOIN: course with faculty name (course.faculty_id -> faculty)
SELECT c.course_id, c.course_name, c.credits, f.faculty_name
FROM course AS c
INNER JOIN faculty AS f ON c.faculty_id = f.faculty_id
ORDER BY c.course_id;

-- 4.3 JOIN of all five tables: rebuilds the original 1NF data
--     (proves that no information was lost during normalization)
SELECT s.student_id, s.student_name, s.city, d.dept_id, d.dept_name,
       c.course_id, c.course_name, c.credits,
       f.faculty_id, f.faculty_name, e.marks
FROM enrollment AS e
INNER JOIN student    AS s ON e.student_id = s.student_id
INNER JOIN department AS d ON s.dept_id    = d.dept_id
INNER JOIN course     AS c ON e.course_id  = c.course_id
INNER JOIN faculty    AS f ON c.faculty_id = f.faculty_id
ORDER BY s.student_id, c.course_id;


-- =====================================================================
-- SECTION 5 (SUPPLEMENTARY) : NORMALIZATION STAGE TABLES
-- These tables only demonstrate the UNF, 1NF and 2NF stages from the
-- document. The SQL queries in Sections 6-8 use the final 3NF tables.
-- =====================================================================

-- 5.1 UNF: one row per student; course details stored as lists
--     (non-atomic values = repeating group). Shown only to demonstrate
--     the problem; this is NOT a good design.
CREATE TABLE unf_student_course (
    student_id     CHAR(4)       NOT NULL,
    student_name   VARCHAR(50)   NOT NULL,
    city           VARCHAR(40)   NOT NULL,
    dept_id        CHAR(3)       NOT NULL,
    dept_name      VARCHAR(50)   NOT NULL,
    course_ids     VARCHAR(100),
    course_names   VARCHAR(200),
    credits_list   VARCHAR(50),
    faculty_ids    VARCHAR(50),
    faculty_names  VARCHAR(200),
    marks_list     VARCHAR(50)
) ENGINE = InnoDB;

INSERT INTO unf_student_course VALUES
 ('S101','Aarav Patil','Pune','D01','Information Technology',
  'C101, C102, C104','Database Management Systems, Operating Systems, Python Programming',
  '4, 3, 2','F01, F02, F01','Prof. Meera Iyer, Prof. Sanjay Rao, Prof. Meera Iyer','85, 72, 90'),
 ('S102','Sneha Deshmukh','Nashik','D01','Information Technology',
  'C101, C103, C104','Database Management Systems, Computer Networks, Python Programming',
  '4, 3, 2','F01, F03, F01','Prof. Meera Iyer, Prof. Kavita Nair, Prof. Meera Iyer','78, 65, 88'),
 ('S103','Rohan Jadhav','Jalna','D02','Computer Science',
  'C101, C102, C103','Database Management Systems, Operating Systems, Computer Networks',
  '4, 3, 3','F01, F02, F03','Prof. Meera Iyer, Prof. Sanjay Rao, Prof. Kavita Nair','92, 81, 74'),
 ('S104','Priya Kulkarni','Pune','D02','Computer Science',
  'C102, C105','Operating Systems, Machine Learning',
  '3, 4','F02, F04','Prof. Sanjay Rao, Prof. Arjun Mehta','58, 79'),
 ('S105','Imran Shaikh','Chhatrapati Sambhajinagar','D03','Data Science',
  'C101, C105','Database Management Systems, Machine Learning',
  '4, 4','F01, F04','Prof. Meera Iyer, Prof. Arjun Mehta','67, 95'),
 ('S106','Neha Joshi','Nashik','D01','Information Technology',
  'C103, C104','Computer Networks, Python Programming',
  '3, 2','F03, F01','Prof. Kavita Nair, Prof. Meera Iyer','70, 83');

SELECT * FROM unf_student_course;

-- 5.2 1NF: one row per (student, course); every value is atomic.
CREATE TABLE nf1_student_course (
    student_id    CHAR(4)      NOT NULL,
    student_name  VARCHAR(50)  NOT NULL,
    city          VARCHAR(40)  NOT NULL,
    dept_id       CHAR(3)      NOT NULL,
    dept_name     VARCHAR(50)  NOT NULL,
    course_id     CHAR(4)      NOT NULL,
    course_name   VARCHAR(50)  NOT NULL,
    credits       INT          NOT NULL,
    faculty_id    CHAR(3)      NOT NULL,
    faculty_name  VARCHAR(50)  NOT NULL,
    marks         INT          NOT NULL,
    CONSTRAINT pk_nf1 PRIMARY KEY (student_id, course_id)
) ENGINE = InnoDB;

INSERT INTO nf1_student_course VALUES
 ('S101','Aarav Patil','Pune','D01','Information Technology','C101','Database Management Systems',4,'F01','Prof. Meera Iyer',85),
 ('S101','Aarav Patil','Pune','D01','Information Technology','C102','Operating Systems',3,'F02','Prof. Sanjay Rao',72),
 ('S101','Aarav Patil','Pune','D01','Information Technology','C104','Python Programming',2,'F01','Prof. Meera Iyer',90),
 ('S102','Sneha Deshmukh','Nashik','D01','Information Technology','C101','Database Management Systems',4,'F01','Prof. Meera Iyer',78),
 ('S102','Sneha Deshmukh','Nashik','D01','Information Technology','C103','Computer Networks',3,'F03','Prof. Kavita Nair',65),
 ('S102','Sneha Deshmukh','Nashik','D01','Information Technology','C104','Python Programming',2,'F01','Prof. Meera Iyer',88),
 ('S103','Rohan Jadhav','Jalna','D02','Computer Science','C101','Database Management Systems',4,'F01','Prof. Meera Iyer',92),
 ('S103','Rohan Jadhav','Jalna','D02','Computer Science','C102','Operating Systems',3,'F02','Prof. Sanjay Rao',81),
 ('S103','Rohan Jadhav','Jalna','D02','Computer Science','C103','Computer Networks',3,'F03','Prof. Kavita Nair',74),
 ('S104','Priya Kulkarni','Pune','D02','Computer Science','C102','Operating Systems',3,'F02','Prof. Sanjay Rao',58),
 ('S104','Priya Kulkarni','Pune','D02','Computer Science','C105','Machine Learning',4,'F04','Prof. Arjun Mehta',79),
 ('S105','Imran Shaikh','Chhatrapati Sambhajinagar','D03','Data Science','C101','Database Management Systems',4,'F01','Prof. Meera Iyer',67),
 ('S105','Imran Shaikh','Chhatrapati Sambhajinagar','D03','Data Science','C105','Machine Learning',4,'F04','Prof. Arjun Mehta',95),
 ('S106','Neha Joshi','Nashik','D01','Information Technology','C103','Computer Networks',3,'F03','Prof. Kavita Nair',70),
 ('S106','Neha Joshi','Nashik','D01','Information Technology','C104','Python Programming',2,'F01','Prof. Meera Iyer',83);

SELECT * FROM nf1_student_course;

-- 5.3 2NF: partial dependencies removed (built from the 1NF table)
CREATE TABLE nf2_student (
    student_id    CHAR(4)      NOT NULL,
    student_name  VARCHAR(50)  NOT NULL,
    city          VARCHAR(40)  NOT NULL,
    dept_id       CHAR(3)      NOT NULL,
    dept_name     VARCHAR(50)  NOT NULL,
    CONSTRAINT pk_nf2_student PRIMARY KEY (student_id)
) ENGINE = InnoDB;

CREATE TABLE nf2_course (
    course_id     CHAR(4)      NOT NULL,
    course_name   VARCHAR(50)  NOT NULL,
    credits       INT          NOT NULL,
    faculty_id    CHAR(3)      NOT NULL,
    faculty_name  VARCHAR(50)  NOT NULL,
    CONSTRAINT pk_nf2_course PRIMARY KEY (course_id)
) ENGINE = InnoDB;

CREATE TABLE nf2_enrollment (
    student_id  CHAR(4)  NOT NULL,
    course_id   CHAR(4)  NOT NULL,
    marks       INT      NOT NULL,
    CONSTRAINT pk_nf2_enrollment PRIMARY KEY (student_id, course_id),
    CONSTRAINT fk_nf2_enr_student FOREIGN KEY (student_id) REFERENCES nf2_student (student_id),
    CONSTRAINT fk_nf2_enr_course  FOREIGN KEY (course_id)  REFERENCES nf2_course (course_id)
) ENGINE = InnoDB;

INSERT INTO nf2_student
    SELECT DISTINCT student_id, student_name, city, dept_id, dept_name
    FROM nf1_student_course;
INSERT INTO nf2_course
    SELECT DISTINCT course_id, course_name, credits, faculty_id, faculty_name
    FROM nf1_student_course;
INSERT INTO nf2_enrollment
    SELECT student_id, course_id, marks
    FROM nf1_student_course;

SELECT * FROM nf2_student;
SELECT * FROM nf2_course;
SELECT * FROM nf2_enrollment;

-- 5.4 Lossless-join check: rows of the 1NF table that CANNOT be rebuilt
--     by joining the 3NF tables. Expected result: 0 (nothing was lost).
SELECT COUNT(*) AS rows_lost_after_3nf
FROM nf1_student_course AS n
WHERE NOT EXISTS (
    SELECT 1
    FROM enrollment AS e
    INNER JOIN student    AS s ON e.student_id = s.student_id
    INNER JOIN department AS d ON s.dept_id    = d.dept_id
    INNER JOIN course     AS c ON e.course_id  = c.course_id
    INNER JOIN faculty    AS f ON c.faculty_id = f.faculty_id
    WHERE e.student_id = n.student_id AND e.course_id = n.course_id
      AND s.student_name = n.student_name AND s.city = n.city
      AND d.dept_id = n.dept_id AND d.dept_name = n.dept_name
      AND c.course_name = n.course_name AND c.credits = n.credits
      AND f.faculty_id = n.faculty_id AND f.faculty_name = n.faculty_name
      AND e.marks = n.marks
);


-- =====================================================================
-- SECTION 6 : REQUIRED QUERIES - DATA RETRIEVAL AND AGGREGATES
-- Run each query separately and take a screenshot of each result.
-- =====================================================================

-- Q1. SELECT all records: display every student.
SELECT * FROM student;

-- Q2. SELECT specific columns: only the name and city of each student.
SELECT student_name, city FROM student;

-- Q3. WHERE: enrollments in which the student scored more than 80 marks.
SELECT student_id, course_id, marks
FROM enrollment
WHERE marks > 80;

-- Q4. WHERE with AND / OR: IT department (D01) students who live
--     in Pune or Nashik. Brackets make OR run before AND.
SELECT student_id, student_name, city, dept_id
FROM student
WHERE dept_id = 'D01' AND (city = 'Pune' OR city = 'Nashik');

-- Q5. ORDER BY ascending: courses from fewest to most credits
--     (course_name is a second sort key for courses with equal credits).
SELECT course_id, course_name, credits
FROM course
ORDER BY credits ASC, course_name ASC;

-- Q6. ORDER BY descending: all marks from highest to lowest.
SELECT e.student_id, s.student_name, e.course_id, e.marks
FROM enrollment AS e
INNER JOIN student AS s ON e.student_id = s.student_id
ORDER BY e.marks DESC;

-- Q7. GROUP BY with aggregate: number of students in each department.
SELECT d.dept_name, COUNT(s.student_id) AS total_students
FROM department AS d
INNER JOIN student AS s ON s.dept_id = d.dept_id
GROUP BY d.dept_id, d.dept_name
ORDER BY d.dept_id;

-- Q8. HAVING: courses whose average marks are above 75.
SELECT c.course_id, c.course_name, ROUND(AVG(e.marks), 2) AS average_marks
FROM course AS c
INNER JOIN enrollment AS e ON e.course_id = c.course_id
GROUP BY c.course_id, c.course_name
HAVING AVG(e.marks) > 75
ORDER BY c.course_id;

-- Q9. SUM(): total credits taken by each student.
SELECT s.student_id, s.student_name, SUM(c.credits) AS total_credits
FROM student AS s
INNER JOIN enrollment AS e ON e.student_id = s.student_id
INNER JOIN course     AS c ON c.course_id  = e.course_id
GROUP BY s.student_id, s.student_name
ORDER BY s.student_id;

-- Q10. AVG(): average marks of all enrollments.
SELECT ROUND(AVG(marks), 2) AS average_marks FROM enrollment;

-- Q11. MAX(): highest marks scored in any course.
SELECT MAX(marks) AS highest_marks FROM enrollment;

-- Q12. MIN(): lowest marks scored in any course.
SELECT MIN(marks) AS lowest_marks FROM enrollment;

-- Q13. COUNT(): total number of students.
SELECT COUNT(*) AS total_students FROM student;


-- =====================================================================
-- SECTION 7 : REQUIRED QUERIES - UPDATE AND DELETE WITH CONDITIONS
-- Both statements use the full primary key in WHERE, so exactly one row
-- is changed and MySQL Workbench "Safe Updates" mode allows them.
-- =====================================================================

-- Q14. UPDATE: after re-evaluation, Priya Kulkarni (S104) gets 63 marks
--      (previously 58) in Operating Systems (C102).
UPDATE enrollment
SET marks = 63
WHERE student_id = 'S104' AND course_id = 'C102';

-- Q15. Verify the UPDATE.
SELECT student_id, course_id, marks
FROM enrollment
WHERE student_id = 'S104';

-- Q16. DELETE: Neha Joshi (S106) drops Computer Networks (C103).
DELETE FROM enrollment
WHERE student_id = 'S106' AND course_id = 'C103';

-- Q17. Verify the DELETE (C103 should no longer appear for S106).
SELECT student_id, course_id, marks
FROM enrollment
WHERE student_id = 'S106';

-- Never run these (shown only as comments): without WHERE they would
-- change / remove EVERY row of the table.
-- UPDATE enrollment SET marks = 0;
-- DELETE FROM enrollment;


-- =====================================================================
-- SECTION 8 (SUPPLEMENTARY) : EXTRA PRACTICE QUERIES
-- Run after Section 7 (they use the updated data).
-- =====================================================================

-- S1. All five aggregate functions in one query, for each course.
SELECT c.course_id, c.course_name,
       COUNT(e.student_id)    AS students,
       SUM(e.marks)           AS total_marks,
       ROUND(AVG(e.marks), 2) AS average_marks,
       MAX(e.marks)           AS highest,
       MIN(e.marks)           AS lowest
FROM course AS c
INNER JOIN enrollment AS e ON e.course_id = c.course_id
GROUP BY c.course_id, c.course_name
ORDER BY c.course_id;

-- S2. WHERE + GROUP BY + HAVING together: students with at least
--     2 courses in which they scored 70 or more.
SELECT student_id, COUNT(*) AS courses_with_70_plus
FROM enrollment
WHERE marks >= 70
GROUP BY student_id
HAVING COUNT(*) >= 2
ORDER BY student_id;

-- S3. Number of courses taught by each faculty member.
SELECT f.faculty_name, COUNT(c.course_id) AS courses_taught
FROM faculty AS f
INNER JOIN course AS c ON c.faculty_id = f.faculty_id
GROUP BY f.faculty_id, f.faculty_name
ORDER BY courses_taught DESC, f.faculty_name;

-- =========================== END OF SCRIPT ===========================
