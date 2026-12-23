MODULE GarmentSorting
    !======================================================================
    ! GarmentSortingModule
    ! Sorting of deformable items (garments) into their containers.
    !======================================================================

    !----------------------------------------------------------------------
    ! Configuration constants
    !----------------------------------------------------------------------
    CONST num nNumGarments   := 5;     ! total garments to sort
    CONST num nNumContainers := 2;     ! total containers in use
    CONST num nClearance     := 50;    ! approach/depart clearance above target [mm]
    CONST num nGripDwell     := 0.3;   ! dwell after closing/opening the gripper [s]

    !---------------------------------------------------------
    ! TOOL & WORK OBJECT
    !---------------------------------------------------------
    PERS tooldata tGripper := [TRUE,[[0,0,117.85],[0.966,0,0,0.259]],[0.59,[0.15,0.01,57.98],[1,0,0,0],0,0,0]];
    PERS wobjdata wobjTable := [FALSE,TRUE,"",[[0,0,0],[1,0,0,0]],[[0,0,0],[1,0,0,0]]];

    ! Symbolic container IDs (match container_A / container_B in the PDDL problem)
    CONST num CONTAINER_A := 1;
    CONST num CONTAINER_B := 2;

    ! Sorting rule: nContainerOfGarment{garmentNo} = target container for that garment
    ! (mirrors the assigned-to facts in garment_sorting_problem.pddl)
    CONST num nContainerOfGarment{5} := [CONTAINER_A, CONTAINER_A, CONTAINER_A,
                                          CONTAINER_B, CONTAINER_B];

    ! Speed / zone data
    VAR speeddata vApproach := v1000;  ! transit moves
    VAR speeddata vPrecise  := v200;   ! final approach / depart near garments
    VAR zonedata  zTransit  := z10;    ! blended zone for transit moves

    ! TODO: replace with actual calibrated home position
    LOCAL CONST robtarget pHome:=[[-310,85,370],[0.00853,0.98276,0.18332,-0.02265],[0,0,0,0],[9E9,9E9,9E9,9E9,9E9,9E9]];

    !----------------------------------------------------------------------
    ! PROC main
    ! Entry point: sorts all configured garments, then returns home.
    !----------------------------------------------------------------------
    PROC main()
        EGP_OPEN;

        FOR nGarment FROM 1 TO nNumGarments DO
            SortGarment nGarment, nContainerOfGarment{nGarment};
        ENDFOR

        MoveJ pHome, vApproach, zTransit, tGripper\WObj:=wobjTable;
    ENDPROC

    !----------------------------------------------------------------------
    ! PROC SortGarment
    ! grasp -> move -> drop for one garment. The grasp and placement points
    ! are provided externally by the perception module.
    !----------------------------------------------------------------------
    PROC SortGarment(num nGarment, num nCont)
        VAR robtarget pPick;
        VAR robtarget pPlace;
        VAR robtarget pPickApproach;
        VAR robtarget pPlaceApproach;

        ! --- Resolve positions from external functions ---
        pPick  := GetObjectPosition(nGarment);
        pPlace := GetContainerTarget(nCont);

        pPickApproach  := Offs(pPick,  0, 0, nClearance);
        pPlaceApproach := Offs(pPlace, 0, 0, nClearance);

        ! --- Grasp ---
        MoveJ pPickApproach, vApproach, zTransit, tGripper\WObj:=wobjTable;
        MoveL pPick, vPrecise, fine, tGripper\WObj:=wobjTable;
        EGP_CLOSE;
        WaitTime nGripDwell;
        MoveL pPickApproach, vPrecise, zTransit, tGripper\WObj:=wobjTable;

        ! --- Move + drop ---
        MoveJ pPlaceApproach, vApproach, zTransit, tGripper\WObj:=wobjTable;
        MoveL pPlace, vPrecise, fine, tGripper\WObj:=wobjTable;
        EGP_OPEN;
        WaitTime nGripDwell;
        MoveL pPlaceApproach, vPrecise, zTransit, tGripper\WObj:=wobjTable;
    ENDPROC

ENDMODULE
