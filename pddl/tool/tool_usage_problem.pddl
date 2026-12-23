; ============================================================
; PROBLEM: place_hammer_on_targets
; Robot: gofa_robot places the hammer head on the targets in order
; ============================================================

(define (problem place_hammer_on_targets)
  (:domain tool_usage)

  ; ----------------------------------------------------------
  ; OBJECTS
  ; ----------------------------------------------------------
  (:objects
    gofa_robot             - robot

    ; tools available in the scene
    hammer_tool            - hammer
    screwdriver_tool       - screwdriver

    ; grasp regions of the tools
    hammer_handle          - grasp_point
    screwdriver_handle     - grasp_point

    ; locations in the workspace
    home_loc               - location     ; robot home position
    tool_rack_loc          - location     ; where tools rest initially
    target_1 target_2 target_3 - target   ; targets, in the demonstrated order

    ; orientation descriptors
    head_down_orient       - orientation  ; hammer head pointing down
  )

  ; ----------------------------------------------------------
  ; INITIAL STATE
  ; ----------------------------------------------------------
  (:init
    ; robot starts at home, gripper empty
    (robot_at          gofa_robot    home_loc)
    (gripper_empty     gofa_robot)

    ; tools are on the rack
    (tool_at           hammer_tool       tool_rack_loc)
    (tool_at           screwdriver_tool  tool_rack_loc)

    ; structural tool properties
    (tool_has_handle   hammer_tool       hammer_handle)
    (tool_is_hammer    hammer_tool)
    (tool_has_handle   screwdriver_tool  screwdriver_handle)

    ; orientation type flags
    (is_head_down_orient head_down_orient)

    ; target order
    (target_due        target_1)
    (target_after      target_1 target_2)
    (target_after      target_2 target_3)
  )

  ; ----------------------------------------------------------
  ; GOAL
  ; ----------------------------------------------------------
  ; The hammer head has been placed on every target, in order, and the
  ; hammer is back on the rack.
  (:goal
    (and
      (head_on       hammer_tool target_1)
      (head_on       hammer_tool target_2)
      (head_on       hammer_tool target_3)
      (tool_at       hammer_tool tool_rack_loc)
      (gripper_empty gofa_robot)
    )
  )
)
