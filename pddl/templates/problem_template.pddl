; ==========================================================================
; PROBLEM TEMPLATE
; Complete this template for the demonstrated task.
;  - Use the domain name of the completed domain.
;  - List the objects and locations observed in the scene, named after
;    their labels (lowercase, words joined by '_').
;  - Describe the initial state of the scene.
;  - Write the goal as the final configuration shown in the demonstration.
; ==========================================================================

(define (problem TASK_NAME_problem)
  (:domain TASK_NAME)

  (:objects
    gofa_robot - robot
    ; objects and locations of the scene
  )

  (:init
    (gripper-empty gofa_robot)
    ; initial state of the scene
  )

  (:goal
    (and
      ; final configuration of the demonstrated task
    )
  )
)
