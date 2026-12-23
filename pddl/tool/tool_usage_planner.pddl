; ============================================================
; PLAN: place_hammer_on_targets
; Ground action sequence for gofa_robot to pick the hammer by
; its handle and place its head on the targets in order.
; ============================================================

; Step 1 – Move from home to the tool rack
(move gofa_robot home_loc tool_rack_loc)

; Step 2 – Grasp the hammer at its handle (NOT the head)
(grasp gofa_robot hammer_tool hammer_handle tool_rack_loc)

; Step 3 – Orient the end-effector so the hammer head points down
(orient gofa_robot hammer_tool head_down_orient tool_rack_loc)

; Steps 4-6 – Place the hammer head on the targets in order
(move gofa_robot tool_rack_loc target_1)
(move gofa_robot target_1 target_2)
(move gofa_robot target_2 target_3)

; Step 7 – Bring the hammer back to the rack and release it
(move gofa_robot target_3 tool_rack_loc)
(gripper_open gofa_robot hammer_tool tool_rack_loc)

; ---- TASK COMPLETE ----
; Postcondition:
;   (head_on hammer_tool target_1..3)       -> TRUE
;   (tool_at hammer_tool tool_rack_loc)     -> TRUE
;   (gripper_empty gofa_robot)              -> TRUE
