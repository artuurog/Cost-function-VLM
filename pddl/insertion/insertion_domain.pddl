; ==========================================================================
; PDDL Domain — Insertion Task
;
; ==========================================================================

(define (domain insertion_task)

  (:requirements
    :strips                    ; basic add/delete effects
    :typing                    ; typed objects
    :negative-preconditions    ; (not ...) allowed in preconditions
  )

  ; ------------------------------------------------------------------------
  ; Types
  ; ------------------------------------------------------------------------
  (:types
    robot    ; the GoFa manipulator arm
    bead     ; wooden perforated bead
    stick    ; vertical stick on the abacus
    location ; workspace region (table or abacus)
  )

  ; ------------------------------------------------------------------------
  ; Predicates
  ; ------------------------------------------------------------------------
  (:predicates

    ; robot state
    (robot-free     ?r - robot)
    ; True when the gripper is open (not holding any bead).

    (robot-holding  ?r - robot  ?b - bead)
    ; True when the gripper is closed around bead ?b.

    (robot-at       ?r - robot  ?loc - location)
    ; True when the end-effector is positioned above location ?loc.

    ; bead state
    (bead-on-table  ?b - bead)
    ; True when bead ?b is resting on the table, not yet picked up.

    (bead-inserted  ?b - bead   ?s - stick)
    ; True after bead ?b has been successfully inserted onto stick ?s.

    ; stick state
    (stick-available ?s - stick)
    ; True when stick ?s can still receive a bead.

    ; location descriptors
    (is-table  ?loc - location)
    (is-abacus ?loc - location)
  )

  ; ------------------------------------------------------------------------
  ; Actions
  ; ------------------------------------------------------------------------

  ; --- grasp ---------------------------------------------------------------
  ; The robot grasps a bead lying on the table.
  ; Precondition: gripper is free, bead is on the table, robot is at table.
  (:action grasp
    :parameters (?r - robot  ?b - bead  ?table - location)
    :precondition (and
      (robot-free    ?r)
      (bead-on-table ?b)
      (robot-at      ?r ?table)
      (is-table      ?table)
    )
    :effect (and
      (not (robot-free    ?r))
      (robot-holding      ?r ?b)
      (not (bead-on-table ?b))
    )
  )

  ; --- move ----------------------------------------------------------------
  ; The robot moves its end-effector, with or without a bead, from one
  ; workspace region to another (table -> abacus, abacus -> table).
  (:action move
    :parameters (?r - robot  ?from - location  ?to - location)
    :precondition (and
      (robot-at      ?r ?from)
      (not (robot-at ?r ?to))
    )
    :effect (and
      (not (robot-at ?r ?from))
      (robot-at      ?r ?to)
    )
  )

  ; --- drop ----------------------------------------------------------------
  ; The robot inserts the held bead onto the target stick and opens the
  ; gripper (precise insertion, 2 mm clearance).
  (:action drop
    :parameters (?r - robot  ?b - bead  ?abacus - location  ?s - stick)
    :precondition (and
      (robot-holding   ?r ?b)
      (robot-at        ?r ?abacus)
      (is-abacus       ?abacus)
      (stick-available ?s)
    )
    :effect (and
      (not (robot-holding ?r ?b))
      (robot-free         ?r)
      (bead-inserted      ?b ?s)
      ; stick-available stays true: multiple beads per stick are allowed.
      ; To model single-bead sticks, uncomment the line below:
      ; (not (stick-available ?s))
    )
  )

)
