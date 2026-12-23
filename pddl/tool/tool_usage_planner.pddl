; ============================================================
; PLAN: place_hammer_on_target
; Ground action sequence for gofa_robot to pick the hammer
; by its handle and place the flat face on target_loc.
; ============================================================

; Step 1 – Move from home to the tool rack
(move gofa_robot home_loc tool_rack_loc)

; Step 2 – Grasp the hammer at its handle (NOT the head)
(grasp gofa_robot hammer_tool hammer_handle tool_rack_loc)

; Step 3 – Orient the end-effector so the hammer flat-face points down
(orient gofa_robot hammer_tool hammer_strike_orient tool_rack_loc)

; Step 4 – Move to the waypoint directly above the target
(move gofa_robot tool_rack_loc above_target_loc)

; Step 5 – Lower the hammer tip (flat face) onto the target and release it
(drop gofa_robot hammer_tool hammer_tip above_target_loc target_loc)

; ---- TASK COMPLETE ----
; Postcondition:
;   (at_target    hammer_tip  target_loc)  -> TRUE
;   (task_complete hammer_tool target_loc) -> TRUE
;   (gripper_empty gofa_robot)             -> TRUE
