; ==========================================================================
; PDDL Plan — Insertion Task
;   N beads  = 3
;   T sticks = 3
;   Robot    = gofa_robot
;
; Action cycle per bead:
;   1. grasp  — grasp bead from table
;   2. move   — carry bead to the abacus
;   3. drop   — insert bead onto its stick and release it
;   4. move   — return gripper to table for next bead
;
; Total actions: 12
; ==========================================================================
; --- Cycle 1: bead1 → stick1 ----------------------------------------
(grasp gofa_robot bead1 table_loc)
(move  gofa_robot table_loc abacus_loc)
(drop  gofa_robot bead1 abacus_loc stick1)
(move  gofa_robot abacus_loc table_loc)

; --- Cycle 2: bead2 → stick2 ----------------------------------------
(grasp gofa_robot bead2 table_loc)
(move  gofa_robot table_loc abacus_loc)
(drop  gofa_robot bead2 abacus_loc stick2)
(move  gofa_robot abacus_loc table_loc)

; --- Cycle 3: bead3 → stick3 ----------------------------------------
(grasp gofa_robot bead3 table_loc)
(move  gofa_robot table_loc abacus_loc)
(drop  gofa_robot bead3 abacus_loc stick3)
(move  gofa_robot abacus_loc table_loc)

; ==========================================================================
; End of plan.
; Goal is satisfied after the last drop action (step 11).
; The final move returns the robot to the table.
; ==========================================================================
