# Product Requirements Document (PRD): Chaotic Storage Lego Sorter

| **Project Name** | Lego Sorter (Chaotic Storage System) |
| :--- | :--- |
| **Version** | 1.3 |
| **Status** | DRAFT |
| **Date** | 2027-01-01 |
| **Owner** | Reg |

---

## 1. Executive Summary
The **Lego Sorter** is an automated storage and retrieval system (ASRS) designed to manage large collections of LEGO bricks. Utilizing a "Chaotic Storage" methodology similar to Amazon fulfillment centers, the system optimizes for storage density and rapid ingestion rather than categorical sorting. The system leverages Computer Vision for part identification, a relational database for inventory tracking, and a simple conveyor feeder that spreads loose bricks under a camera and drops them into numbered bins.

The machine's design, and the reasons behind it, are in [mechanical/README.md](./mechanical/README.md). In this document, "box" and "bin" mean the same thing.

### 1.1 What changed in version 1.2
| Area | Version 1.1 | Version 1.2 | Why |
| :--- | :--- | :--- | :--- |
| Bricks per box | 30 | 80, up to 100 | 10,000 bricks would need over 330 boxes at 30 each, and 125 at 80. |
| Brick feed | Single file, 10mm gaps | Spread out, some overlap allowed | All bricks go into the same box, so the camera only has to see them all. |
| Controller | Raspberry Pi with GPIO | PC with USB relays | Fewer parts, and the vision software already runs on a PC. |
| Rejecting bricks | Servo diverter, re-circulate | None. Store and flag | Simpler machine. |
| Moving boxes | Stepper gantry or carousel | Bin belt or by hand | Simpler machine. |
| Retrieval | Delivered to a collection point | The system says which box, a person fetches it | Follows from removing the gantry. |
| Imaging | Enclosed, with LED lighting | Open, with a fixed lamp and a light belt | Simpler machine. |
| Emergency stop | Required | **Still required** | Safety. |

### 1.2 What changed in version 1.3
| Area | Version 1.2 | Version 1.3 | Why |
| :--- | :--- | :--- | :--- |
| Main camera | Over the drop, looking down | Downstream, 60 degrees up, looking across the belt | The tracking software needs bricks to enter from the side of the picture. |
| Second camera | None | At the back, 45 degrees up | Shows how tall bricks are. The software already supports it. |
| Stopping the slow belt | When a brick lands | When a brick enters the picture | The camera no longer sees the drop. |
| Jam detection | Blocked drop | Brick stuck in the picture, or none arriving | The same. |
| Emergency stop | Missing from the design | Designed, not yet bought or tested | Closes the gap in version 1.2. |

## 2. Problem Statement
Managing a large LEGO collection by part type requires:
1.  **Excessive Space:** Thousands of bins are needed for thousands of part types, often mostly empty.
2.  **Manual Labor:** Pre-sorting parts into specific categories is time-consuming and error-prone.
3.  **Inefficient Retrieval:** Finding a specific part in a large collection "by eye" is slow.

## 3. Goals & Success Metrics
### 3.1 Primary Goals
-   **Automate Ingestion:** Eliminate the need for manual sorting.
-   **Maximize Density:** Store 80 random bricks in each 1 litre box, whatever their type.
-   **Precision Retrieval:** Instantly name the box that holds any specific brick.

### 3.2 Key Performance Indicators (KPIs)
-   **Ingestion Rate:** At least 30 bricks/minute, averaged over an hour with box swaps included. Target: 60 bricks/minute while feeding.
-   **Identification Accuracy:** >95% correct classification (Part ID + Color), measured on real bricks moving on the belt.
-   **Count Accuracy:** The logged count is within 2 bricks of the real count for 95% of boxes.
-   **Storage Efficiency:** 90% average fill rate per box (approx 72/80 bricks).
-   **Retrieval Latency:** System identifies the optimal retrieval box in <100ms.

## 4. User Stories

| ID | Persona | Story | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| **US-01** | The Sorter | As a user, I want to dump a pile of bricks into the machine so that I don't have to sort them by hand. | Machine accepts bulk input, spreads the parts out, identifies them and drops them into a box. The user only removes oversized parts first, refills the hopper and handles full boxes. |
| **US-02** | The Builder | As a user, I want to request a "Red 2x4 Brick" so that I can finish my build. | System searches the DB and shows the number of the best box to fetch. The user fetches it by hand. |
| **US-03** | The Builder | As a user, I want to see a list of my total inventory so I know what I can build. | Web UI displays a searchable, filterable table of all parts currently in storage. |
| **US-04** | The Operator | As a user, I want to know when the system is jammed or full so I can intervene. | System stops motors and alerts via the Dashboard if bricks jam, an error occurs, or no empty box is ready. |

## 5. Functional Requirements

### 5.1 Ingestion & Vision System (The Eyes)
-   **FR-VIS-01 (Separation):** The hardware MUST spread bulk bricks out so that no more than 20% overlap another brick when seen from above. Single file is not required.
    -   *Gap:* In simulation, 20 to 24% overlap when the camera meters the feed, and 11 to 18% on a timer at half the speed.
    -   *Input limit:* Parts up to a 2x8 brick. Parts wider than two studs are removed by hand first.
-   **FR-VIS-02 (Detailed Imaging):** The Vision System MUST capture images of each brick while it moves on the belt (about 76mm/s), from a fixed camera 55 to 65 degrees above the belt, looking across it. The picture MUST be at least 1280 x 720.
    -   A second fixed camera, 35 to 50 degrees above the belt, MUST see the same stretch. If it fails, the system SHOULD carry on with the main camera alone.
-   **FR-VIS-03 (Classification):** The ML Model MUST output `PartID`, `ColorID`, and `ConfidenceScore`.
    -   *Constraint:* If Confidence < 80%, the brick is stored as normal and flagged for manual review. There is no reject path.
-   **FR-VIS-04 (Latency):** Image processing and inference MUST complete within 500ms per brick, and keep up with several bricks in view at once.
-   **FR-VIS-05 (Multiple Bricks):** The Vision System MUST detect every brick in view, including touching ones, and follow each one from frame to frame so that it is counted once.
-   **FR-VIS-06 (Feed Signal):** The Vision System MUST signal the slow belt to stop within 200ms of a brick entering the picture. This does not have to wait for classification.
-   **FR-VIS-07 (Overlap Flag):** If bricks overlap so much that they cannot be told apart, the current box MUST be marked `NEEDS_RECOUNT`.

### 5.2 Core Logic & Database (The Brain)
-   **FR-LOG-01 (Chaotic Assignment):** The logic MUST assign the current identified brick to the active "Fill Box".
-   **FR-LOG-02 (Box Capacity):** The system MUST track the item count of every box.
    -   *Rule:* Target count = 80 items by default, and configurable. Hard limit = 100 items.
    -   *Action:* When the target is reached, stop feeding, wait for the fast belt to clear, mark the box as `FULL`, then swap to an `EMPTY` box.
    -   *Late bricks:* Any brick that lands after the target is logged in the box it fell into.
-   **FR-LOG-03 (Inventory Ledger):** The Database MUST maintain an immutable record of `(PartID, ColorID, ConfidenceScore, BoxID, Timestamp)` for every insertion.
-   **FR-LOG-04 (Optimization):** The Retrieval Algorithm MUST prioritize boxes that contain the *most* requested items (if retrieving a list) or any box that holds the item, with the highest confidence first (if retrieving a single item).

### 5.3 Hardware Control (The Body)
-   **FR-HW-01 (Platform):** Master controller MUST be a **PC** that switches the motors through USB relays. Relay control MAY run on the host outside Docker, as the webcam server does on Windows.
-   **FR-HW-02 (Actuation):**
    -   **Slow belt:** Bought 12V conveyor. The software starts and stops it to meter bricks.
    -   **Fast belt:** Bought 12V conveyor. Runs at a constant speed while feeding.
    -   **Box swap:** A third bought conveyor that moves the next box into place, or a prompt for the user to swap boxes by hand. *Open decision.*
-   **FR-HW-03 (Jam Detection):** If a brick stays still in the picture for 5 seconds, or no brick arrives for 30 seconds while feeding, the system MUST stop the belts and alert the user. Both times are starting values to be tuned.
-   **FR-HW-04 (Safety):** Emergency Stop (physical button) and Software Stop (UI button) MUST each immediately cut power to **all** motors. The Emergency Stop MUST work without the software, and the motors MUST NOT restart by themselves when it is released.
    -   *Status:* The design has a no-volt-release switch ahead of all three belts, and a relay on each. The switch is untested, and the Software Stop is not written.

### 5.4 User Interface (The Face)
-   **FR-UI-01 (Technology):** **Next.js** application running on the local network (the PC's IP address).
-   **FR-UI-02 (Live Feed):** The Dashboard MUST show the live camera feed with an overlay of the "Detected Object" bounding box and label.
-   **FR-UI-03 (Inventory Explorer):** A data grid view showing `Part Image`, `Part Name`, `Color`, `Quantity`, and `Box Locations`.
-   **FR-UI-04 (Manual Control):** "Developer Mode" UI to manually jog motors and toggle actuators for maintenance.

## 6. Non-Functional Requirements
-   **NFR-01 (Reliability):** The system should be able to run for 1 hour without a software crash.
-   **NFR-02 (Maintainability):** Codebase MUST be modular (Vision, Logic, HW drivers decoupled).
-   **NFR-03 (Portability):** The Vision and Logic systems MUST run in **Docker containers** to ensure identical behavior on any PC.
-   **NFR-04 (Data Integrity):** The SQLite database MUST be backed up periodically (or on shutdown) to prevent inventory loss.

## 7. Risks & Mitigation
| Risk | Severity | Mitigation |
| :--- | :--- | :--- |
| Lighting changes affect recognition accuracy. | High | Use a fixed lamp, a fixed camera and a white belt. Recalibrate the background at the start of each run. Add a hood only if tests show it is needed. |
| The vision code now tracks several moving bricks, but has not been tried with this camera, light or belt. | High | Test on video from the chosen webcam and one belt before buying the rest. |
| The camera moves after calibration. | High | Both cameras on one rigid cradle. Recalibrate after a hard knock. |
| Round pieces roll off the belt after they are logged. | Medium | Measure it on the real belt. Add short strips after the picture if needed. |
| Bricks overlap under the camera (about 1 in 5 in simulation). | High | Pause the slow belt after each drop, and flag the box for a recount (FR-VIS-07). |
| Real bricks feed worse than the simulation. | High | Print the hopper and test it on one belt before building the rest. |
| Similar parts (e.g., 1x2 vs 1x3 plate) are misidentified. | Medium | Use reference object for scale or measure pixel length of the bounding box. |
| Bricks jam in the hopper or at the drop. | Medium | Stop and alert when bricks stop arriving (FR-HW-03). |
| Fingers, hair or sleeves caught at the belt ends. | Medium | Low-voltage motors, Emergency Stop (FR-HW-04), and a warning on the machine. |
| Database corruption. | Low | Use Write-Ahead Logging (WAL) mode in SQLite; frequent backups. |

## 8. Development Roadmap (Phased)
1.  **Phase 1: Computer Vision (Dockerized)** - Creating the "Eye" that can see.
    -   *Gate:* Name the bricks in an overhead photo of 100 mixed bricks well enough to justify the hardware. Do this before buying the belts.
2.  **Phase 2: The Brain (API & DB)** - Creating the memory and logic.
3.  **Phase 3: The Face (UI)** - Creating the interface.
4.  **Phase 4: The Body (Hardware)** - Building the feeder in [mechanical/](./mechanical/README.md) and connecting it to the software.
