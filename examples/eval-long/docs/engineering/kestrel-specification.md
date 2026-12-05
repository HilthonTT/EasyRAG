# Class 640 "Kestrel" Technical Specification

Harrowmere Valley Railways Fleet Engineering, document FE-640-001, Revision F, December 2025.
Prepared by the Fleet Engineering Manager, Priyanka Holmgren, with Varnholt Rail Systems. This
document summarises the as-built design of the Class 640 fleet and its maintenance regime. It is
used by depot staff, drivers' instructors and the Fleet Controller.

## 1. Overview

The Class 640 "Kestrel" is a four-car electric multiple unit (EMU) with an onboard traction battery,
built by Varnholt Rail Systems at its Nordhaven works. HVR ordered 24 units, numbered 640-001 to
640-024. The fleet is allocated to Marlpit Sidings and works Eastern Line services, with a trial
battery service on the Coastal Branch.

Each unit is formed of two driving motor cars (DMA and DMB) and two intermediate trailers (TPS and
TS). The TPS car carries the pantograph and the main transformer; the TS car carries the traction
battery and the universal-access toilet.

Units can work in multiple — up to three units, or 12 cars, coupled together — although platform
lengths on the Eastern Line limit service trains to two units (8 cars).

## 2. Principal dimensions and performance

| Parameter | Value |
| --------- | ----- |
| Length over couplers (four cars) | 96.4 m |
| Width | 2.74 m |
| Height (pantograph lowered) | 3.86 m |
| Tare weight | 162 tonnes |
| Maximum service speed | 100 mph (161 km/h) |
| Traction power (25 kV AC) | 2.2 MW |
| Traction power (battery) | 1.1 MW |
| Starting acceleration | 1.1 m/s² |
| Seats | 238 (including 16 first class) |
| Standing capacity (crush load) | 312 |
| Wheel diameter (new) | 850 mm |
| Wheel diameter (scrap) | 780 mm |

The maximum service speed of 100 mph matches the line speed between Hessle Moor and Brackenhythe.
Software limits the speed to 75 mph when the unit is running on battery power.

## 3. Traction and power

### 3.1 Overhead supply

The unit draws power from the 25 kV AC overhead line through a single-arm pantograph on the TPS car.
The main transformer feeds two traction converters, one in each driving car, which supply four
asynchronous traction motors per driving car. Regenerative braking returns energy to the overhead
line; during testing on the Eastern Line about 22 per cent of traction energy was recovered.

### 3.2 Battery

The traction battery is a lithium-titanate pack with a usable capacity of 450 kWh. On a full charge
the unit has a range of 55 kilometres on battery alone on level track, reduced to about 40
kilometres in winter when heating is in use. The battery is charged from the overhead line while
running under the wires and by regenerative braking. A full charge from 20 per cent takes about 25
minutes under the wires.

The battery is designed for a life of 12 years or 15,000 full charge cycles, whichever comes first.
Varnholt guarantees that the usable capacity will not fall below 80 per cent of its new value during
the first 8 years.

### 3.3 Battery operation on the Coastal Branch

The Coastal Branch from Corran Bridge to Fennick Halt is 23 kilometres long and not electrified, so a
round trip is 46 kilometres. During the trial that began in November 2025, units charge under the
wires on the Eastern Line before the trip and must leave Corran Bridge with at least 90 per cent
charge. The Fleet Controller must not allocate a unit to a branch round trip if its battery health
indicator shows less than 85 per cent. A charging facility at Fennick Halt is being considered.

### 3.4 Auxiliary supplies

Auxiliary converters in each trailer car provide 400 V three-phase power for heating, air
conditioning, lighting and compressors. If the overhead supply is lost and the battery is depleted,
emergency batteries keep the lighting, doors, communications and CCTV working for at least 3 hours.

## 4. Bogies, brakes and wheels

### 4.1 Bogies

Each car has two bogies. Motor bogies are fitted under the driving cars and trailer bogies under the
intermediate cars. The bogies have air suspension and are fitted with wheel slide protection.

### 4.2 Brakes

The brakes are electro-pneumatic, blended with regenerative braking. Each motor bogie has disc brakes
on the wheels; each trailer bogie has axle-mounted discs. The emergency braking rate is 1.2 m/s². A
magnetic track brake is fitted to the leading bogie of each driving car for use in emergency braking
in low adhesion.

### 4.3 Sanders

Sanders are fitted to every axle of the driving cars, and their sand hoppers hold 60 kilograms
each. Sand is applied automatically when wheel slide is detected and manually when the driver
operates the sanding button.

### 4.4 Wheel profiles

Wheels are turned on the underfloor wheel lathe at Marlpit Sidings when flats or profile wear are
detected, and in any case every 160,000 kilometres. A wheelset is scrapped when its diameter reaches
780 mm.

## 5. Doors and passenger saloons

### 5.1 Doors

Each car has two pairs of sliding plug doors on each side, with a clear width of 1,300 mm. Doors are
controlled by the door control unit, running door control software currently at version 4.2. The
doors have obstacle detection: if a door meets resistance while closing it reopens and then tries
to close again, up to three times. Under version 4.2, an object of 20 millimetres or wider must be
detected at any point of the door stroke.

The door interlock prevents traction power being applied unless all doors are closed and locked.
The "doors closed" indicator in the cab is lit only when the interlock is made.

### 5.2 Accessibility

Each unit has four wheelchair spaces, two in each driving car, with call-for-aid buttons. The
universal-access toilet in the TS car is equipped with an emergency alarm. Doors have a step at
platform height, with a gap filler that extends automatically at stations where the gap exceeds 75
mm.

### 5.3 Saloon features

Saloons have air conditioning, USB-C and power sockets at every seat bay, free Wi-Fi, and passenger
information screens showing the next stops and connections. Seating is arranged in a mix of airline
and bay layouts. There are 24 bicycle spaces per unit, in two multi-use areas.

## 6. Cab and train systems

### 6.1 The driving cab

Each driving car has a full-width cab with a central driving position. Controls include a combined
power and brake controller, the train management system display, the in-cab CCTV monitors used for
driver dispatch, and the train radio.

### 6.2 Train management system

The train management system (TMS) monitors all main systems and transmits fault data in real time to
the Fleet Controller and to the Varnholt support team at Marlpit Sidings. Faults are graded A
(train must be withdrawn), B (withdraw at the end of the day) or C (deal with at the next exam).

### 6.3 Data recorder and CCTV

Each unit has an on-train data recorder (OTDR), which records speed, brake and power demands, door
operation and driver vigilance actions. Data is downloaded automatically when the unit enters Marlpit
Sidings. Each unit also has 32 CCTV cameras, including forward- and rear-facing cameras; CCTV images
are stored on the unit for 31 days, unless saved for an investigation.

### 6.4 Driver vigilance

A driver vigilance device requires the driver to acknowledge an alert every 60 seconds when the
controls are not being used. If the driver does not acknowledge within 7 seconds, the emergency brake
is applied.

## 7. Maintenance regime

### 7.1 Exam intervals

Kestrel units are maintained at Marlpit Sidings under the following regime:

| Exam | Interval | Duration | Main content |
| ---- | -------- | -------- | ------------ |
| Daily check | Every 24 hours | 30 minutes | Visual check, TMS fault review, cleaning |
| A exam | Every 7 days or 5,000 km | 4 hours | Brakes, doors, pantograph, sanders |
| B exam | Every 30,000 km | 1 shift | Bogies, couplers, HVAC filters, battery health |
| C exam | Every 120,000 km | 3 shifts | Traction equipment, door mechanisms, transformer oil |
| Heavy overhaul | Every 8 years | 6 weeks | Bogie overhaul, interior refurbishment |

### 7.2 Pantograph inspection

The pantograph carbon strip is inspected by the automatic inspection gantry every time the unit
enters Marlpit Sidings. If a unit has not passed through the gantry for 48 hours, the pantograph must
be inspected visually from the depot walkway before the unit next enters service. Carbon strips are
replaced when worn to 5 mm.

### 7.3 Battery maintenance

Battery health is checked at every B exam. A full capacity test is carried out every 2 years. Battery
modules are replaced individually if their capacity falls below 75 per cent of the pack average.

### 7.4 Warranty and support

Each unit is under the manufacturer's warranty for 24 months from acceptance. During this period
Varnholt is responsible for correcting design and manufacturing defects. Varnholt engineers are based
at Marlpit Sidings under the Technical Support and Spares Supply Agreement.

## 8. Reliability targets

The contract with Varnholt sets a reliability target of 15,000 miles per technical incident by the
end of 2026, rising to 25,000 miles by the end of 2028. A technical incident is any fault causing a
delay of 3 minutes or more, or a cancellation. Availability must be at least 92 per cent: at least 22
of the 24 units should be available for service each morning once the fleet is complete.

## 9. Comparison with the Class 312

| Feature | Class 312 "Heron" | Class 640 "Kestrel" |
| ------- | ----------------- | ------------------- |
| Builder | Dunhallow Carriage Works | Varnholt Rail Systems |
| Year built | 1994 | 2024–2026 |
| Cars per unit | 2 | 4 |
| Power | Diesel, 2 × 350 hp engines | 25 kV AC electric and battery |
| Maximum speed | 90 mph | 100 mph |
| Seats per unit | 122 | 238 |
| Number in fleet | 42 | 24 |
| Depot | Tallow Lane | Marlpit Sidings |

The Class 312 will remain in service on the Western and Upland Lines until at least 2030, when the
spares contract with Dunhallow Carriage Works is due to end. Nineteen units will be released from the
Eastern Line once the Kestrel fleet is complete.

## 10. Known issues and modifications

### 10.1 Door control software

Door control software version 4.1 did not reliably detect thin objects near the end of the door
stroke. This was found after a passenger was trapped at Corran Bridge in September 2025. Version 4.2,
supplied by Varnholt under warranty, was installed on all units by 31 October 2025.

### 10.2 Air conditioning

Early units suffered compressor failures in hot weather during summer 2025. Varnholt replaced the
compressors on units 640-001 to 640-012 with an uprated design. Later units are fitted with the
uprated compressor from new.

### 10.3 Pantograph cameras

Following the dewirement at Marlpit Sidings in June 2025, cameras are being fitted to the pantograph
inspection gantry so that pantograph contact can be recorded. The work is due for completion in
March 2026.

### 10.4 Modification register

All modifications are recorded in the modification register maintained at Marlpit Sidings.
Modifications affecting safety-critical systems must be approved by the Engineering Director before
being fitted.

## 11. Testing and acceptance

### 11.1 Factory testing

Every unit undergoes a static and dynamic test programme at Nordhaven before delivery. Static tests
cover insulation resistance, door operation, brake performance and the TMS. Dynamic tests are run on
Varnholt's 6-kilometre test track at Nordhaven, where each unit must complete at least 1,000
fault-free kilometres before it is released for delivery.

### 11.2 Delivery

Units are delivered to Marlpit Sidings by road on low-loader trailers, one car at a time, and
assembled on road 1. The journey from Nordhaven takes three days. Delivery moves are planned with the
county police and take place at night.

### 11.3 Acceptance

After delivery, each unit completes a programme of tests on the Eastern Line, including at least
3,000 kilometres of fault-free running, before HVR issues an acceptance certificate. The acceptance
date starts the unit's 24-month warranty and determines when the first A exam falls due. The
Engineering Director signs the acceptance certificate on the recommendation of the Fleet
Engineering Manager.

The first unit, 640-001, was delivered in October 2024 and accepted on 11 April 2025. By 31 December
2025, 17 units had been accepted. The seven remaining units, 640-018 to 640-024, are due to be
accepted by the end of June 2026.

### 11.4 Type approval

The fleet received its authorisation to enter passenger service from the national rail safety
regulator on 23 May 2025, following review of the safety case prepared by Varnholt and the
independent assessor, Halvorsen Rail Assurance.

## 12. Fire safety

### 12.1 Materials and detection

The interior materials of the Kestrel meet the highest fire hazard level for passenger trains running
in tunnels, because the Eastern Line passes through the 1,212-metre Pellworth Tunnel. Smoke detectors
are fitted in every saloon, in the toilet, in the equipment cubicles and in each cab. The traction
battery has its own thermal monitoring system with 96 temperature sensors.

### 12.2 Battery fire protection

If the battery management system detects a thermal event, it isolates the affected module, alerts the
driver and the Fleet Controller, and activates a water-mist suppression system in the battery
enclosure. The driver must stop the train at the next station, or at a safe location outside the
Pellworth Tunnel, and evacuate the TS car.

### 12.3 Extinguishers and evacuation

Each car carries two fire extinguishers. Emergency door release handles are fitted at every doorway,
and detrainment ladders are stored in each cab. Each unit carries emergency evacuation lighting at
floor level along the saloon gangways.

## 13. Coupling and rescue

### 13.1 Automatic couplers

Kestrel units are fitted with automatic couplers at each end, which join the mechanical, electrical
and pneumatic connections in one movement. Coupling must be carried out at a speed of no more than 2
mph. Units can couple only to other Class 640 units in normal service.

### 13.2 Rescue of a failed unit

A failed Kestrel can be rescued by another Kestrel unit using the automatic coupler. Rescue by a Class
312 unit or a locomotive requires a transition coupler, two of which are kept at Marlpit Sidings and
one at Tallow Lane Depot. When a failed unit is being propelled or hauled, the maximum speed is 30
mph, and the rescue must be authorised by the Duty Control Manager.

## 14. Fleet numbering and naming

Units are numbered 640-001 to 640-024. Car numbers follow the pattern 64101–64124 (DMA), 64201–64224
(TPS), 64301–64324 (TS) and 64401–64424 (DMB). Six units are being named after places on the Eastern
Line chosen by a public vote: 640-001 "Spirit of Quarnby", 640-004 "Wrenmouth Wayfarer", 640-007
"Hessle Moor", 640-010 "Pellworth Pioneer", 640-013 "Brackenhythe Belle" and 640-016 "Corran
Bridge". Naming ceremonies are planned for 2026.

## 15. Document control

Revision F of this specification incorporates door control software version 4.2, the uprated air
conditioning compressor and the Coastal Branch battery trial conditions. Earlier revisions are
withdrawn. Questions about this document should be addressed to the Fleet Engineering Manager at
Marlpit Sidings.
