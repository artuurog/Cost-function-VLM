; ============================================================
; DOMAIN: tool_usage
; Robot: gofa_robot
; Tools: hammer, screwdriver
; Task:  pick the hammer by its handle and place its head on
;        the targets in the demonstrated order
; ============================================================

(define (domain tool_usage)

  (:requirements
    :typing
    :negative-preconditions
    :conditional-effects
  )

  ; ----------------------------------------------------------
  ; TYPES
  ; ----------------------------------------------------------
  (:types
    robot          ; the manipulator (gofa_robot)
    tool           ; any manipulable tool
    hammer         - tool   ; subtype: hammer
    screwdriver    - tool   ; subtype: screwdriver
    location       ; a pose / position in the workspace
    target         - location  ; a location the hammer head is placed on
    grasp_point    ; the designated handle region of a tool
    orientation    ; an end-effector orientation descriptor
  )

  ; ----------------------------------------------------------
  ; PREDICATES
  ; ----------------------------------------------------------
  (:predicates

    ; --- robot state ---
    (robot_at          ?r - robot    ?l - location)
    (gripper_empty     ?r - robot)
    (gripper_holding   ?r - robot    ?t - tool)

    ; --- tool properties ---
    (tool_at           ?t - tool     ?l - location)
    (tool_has_handle   ?t - tool     ?g - grasp_point)
    (tool_is_hammer    ?t - tool)

    ; --- orientation ---
    (end_effector_orientation ?r - robot ?o - orientation)
    (is_head_down_orient      ?o - orientation)  ; hammer head pointing down
    (head_down         ?t - tool     ?r - robot) ; hammer held head-down

    ; --- target order ---
    (target_due        ?l - location)                 ; next target to touch
    (target_after      ?l1 - location ?l2 - location) ; l2 follows l1

    ; --- task progress ---
    (head_on           ?t - tool     ?l - location)   ; head placed on target
  )

  ; ----------------------------------------------------------
  ; ACTIONS  (atomic skills: grasp, orient, move, gripper_open)
  ; ----------------------------------------------------------

  ; --- GRASP ------------------------------------------------------
  ; Move the gripper to the tool handle and close the gripper.
  ; The robot must be at the tool location and the gripper must be free.
  (:action grasp
    :parameters (?r - robot ?t - tool ?g - grasp_point ?l - location)
    :precondition (and
      (robot_at        ?r ?l)
      (tool_at         ?t ?l)
      (tool_has_handle ?t ?g)
      (gripper_empty   ?r)
    )
    :effect (and
      (gripper_holding ?r ?t)
      (not (gripper_empty ?r))
      (not (tool_at ?t ?l))
    )
  )

  ; --- ORIENT -----------------------------------------------------
  ; Rotate the end-effector holding the tool to the given orientation.
  ; The head-down orientation makes the hammer ready to touch targets.
  (:action orient
    :parameters (?r - robot ?t - tool ?o - orientation ?l - location)
    :precondition (and
      (gripper_holding ?r ?t)
      (robot_at        ?r ?l)
    )
    :effect (and
      (end_effector_orientation ?r ?o)
      (when (and (tool_is_hammer ?t) (is_head_down_orient ?o))
            (head_down ?t ?r))
    )
  )

  ; --- MOVE -------------------------------------------------------
  ; Move the robot (with or without a tool) from one location to another.
  ; Moving the head-down hammer onto the target that is due places the
  ; hammer head on it, and the following target becomes due.
  (:action move
    :parameters (?r - robot ?from - location ?to - location)
    :precondition (and
      (robot_at ?r ?from)
    )
    :effect (and
      (robot_at     ?r ?to)
      (not (robot_at ?r ?from))
      (forall (?t - tool)
        (when (and (gripper_holding ?r ?t) (head_down ?t ?r) (target_due ?to))
              (and (head_on ?t ?to) (not (target_due ?to)))))
      (forall (?t - tool ?n - location)
        (when (and (gripper_holding ?r ?t) (head_down ?t ?r) (target_due ?to)
                   (target_after ?to ?n))
              (target_due ?n)))
    )
  )

  ; --- GRIPPER_OPEN -----------------------------------------------
  ; Open the gripper to release the tool at the current location.
  (:action gripper_open
    :parameters (?r - robot ?t - tool ?l - location)
    :precondition (and
      (gripper_holding ?r ?t)
      (robot_at        ?r ?l)
    )
    :effect (and
      (gripper_empty      ?r)
      (tool_at            ?t ?l)
      (not (gripper_holding ?r ?t))
      (not (head_down     ?t ?r))
    )
  )

)
