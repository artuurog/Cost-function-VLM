; ==========================================================================
; DOMAIN TEMPLATE
; Complete this template to describe the demonstrated task.
;  - Rename the domain.
;  - Add the object types and the predicates the task needs (object state,
;    spatial relations such as on / inside / above, task-level flags).
;  - Keep only the actions the task needs. Every action is one of the robot
;    atomic skills below: do not add other actions. Extend parameters,
;    preconditions and effects to the task, keeping the target of grasp,
;    move and drop as the LAST parameter.
; ==========================================================================

(define (domain TASK_NAME)

  (:requirements :strips :typing :negative-preconditions :conditional-effects)

  (:types
    robot
    object
    location
    ; add task-specific types here (e.g. block - object, container - location)
  )

  (:predicates
    (gripper-empty ?r - robot)
    (holding ?r - robot ?o - object)
    (at ?o - object ?l - location)
    (robot-at ?r - robot ?l - location)
    ; add task-specific predicates here
  )

  ; grasp: close the gripper on object ?o at location ?l
  (:action grasp
    :parameters (?r - robot ?o - object ?l - location)
    :precondition (and (gripper-empty ?r) (at ?o ?l))
    :effect (and (holding ?r ?o) (not (gripper-empty ?r)) (not (at ?o ?l)))
  )

  ; move: move the end-effector (and the held object, if any) to location ?to
  (:action move
    :parameters (?r - robot ?from - location ?to - location)
    :precondition (robot-at ?r ?from)
    :effect (and (robot-at ?r ?to) (not (robot-at ?r ?from)))
  )

  ; drop: place the held object ?o at the target location ?l and open the gripper
  (:action drop
    :parameters (?r - robot ?o - object ?l - location)
    :precondition (and (holding ?r ?o) (robot-at ?r ?l))
    :effect (and (at ?o ?l) (gripper-empty ?r) (not (holding ?r ?o)))
  )

  ; orient: rotate the end-effector holding ?o to orientation ?or at location ?l
  ; (declare an orientation type when the task needs this skill)
  ; (:action orient
  ;   :parameters (?r - robot ?o - object ?or - orientation ?l - location)
  ;   ...)

  ; gripper_open / gripper_close: open or close the gripper without moving
  ; (:action gripper_open  :parameters (?r - robot ?o - object ?l - location) ...)
  ; (:action gripper_close :parameters (?r - robot ?o - object ?l - location) ...)
)
