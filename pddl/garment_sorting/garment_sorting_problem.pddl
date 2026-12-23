(define (problem garment-sorting-5-garments)

  ;; Reference the domain defined above
  (:domain garment-sorting-task)

  ;; -----------------------------------------------------------------------
  ;; Objects
  ;; -----------------------------------------------------------------------
  (:objects
    gofa_robot                          - robot

    garment1 garment2 garment3 garment4 garment5 - item

    container_A container_B             - container

    table_loc container_A_loc container_B_loc - location
  )

  ;; -----------------------------------------------------------------------
  ;; Initial State
  ;; -----------------------------------------------------------------------
  (:init

    ;; --- Robot initial configuration ---
    (robot-at    gofa_robot table_loc)  ; arm starts at the table
    (gripper-empty gofa_robot)          ; gripper starts open / empty

    ;; --- Garments on the table ---
    (on-table    garment1)  (item-at garment1 table_loc)
    (on-table    garment2)  (item-at garment2 table_loc)
    (on-table    garment3)  (item-at garment3 table_loc)
    (on-table    garment4)  (item-at garment4 table_loc)
    (on-table    garment5)  (item-at garment5 table_loc)

    ;; --- Container positions ---
    (container-at container_A container_A_loc)
    (container-at container_B container_B_loc)

    ;; --- Sorting assignments (encodes the sorting rule) ---
    ;; garment1, garment2, garment3 belong to container_A (first garment category)
    (assigned-to garment1 container_A)
    (assigned-to garment2 container_A)
    (assigned-to garment3 container_A)
    ;; garment4, garment5 belong to container_B (second garment category)
    (assigned-to garment4 container_B)
    (assigned-to garment5 container_B)
  )

  ;; -----------------------------------------------------------------------
  ;; Goal
  ;; -----------------------------------------------------------------------
  ;; All garments must end up inside their assigned containers.
  ;; The order of operations is unconstrained at the PDDL level;
  ;; the planner will find an optimal sequence of grasp/move/drop actions.
  ;; -----------------------------------------------------------------------
  (:goal
    (and
      (in-container garment1 container_A)
      (in-container garment2 container_A)
      (in-container garment3 container_A)
      (in-container garment4 container_B)
      (in-container garment5 container_B)
    )
  )

)
