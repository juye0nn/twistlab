// TwistRig firmware: two steppers (twist + slide) driven over USB serial.
// Hardware: Arduino Uno + CNC shield (or 2x A4988/DRV8825), 2x NEMA17.
//   Twist axis: NEMA17 -> GT2 belt 20T:60T -> rotating frame holding layer 2
//   Slide axis: NEMA17 -> T8 lead screw (8 mm/rev) -> linear carriage
// Library: AccelStepper (Library Manager -> "AccelStepper" by Mike McCauley)
//
// Serial protocol (115200 baud, newline-terminated):
//   M <dtheta_deg> <dslide_mm>   relative move, replies "OK <theta> <slide>" when done
//   G <theta_deg> <slide_mm>     absolute move
//   Z                            set current position as zero
//   P                            report position
//   E <0|1>                      disable/enable drivers

#include <AccelStepper.h>

// CNC shield v3 pin map: X axis = twist, Y axis = slide
const int TWIST_STEP = 2, TWIST_DIR = 5;
const int SLIDE_STEP = 3, SLIDE_DIR = 6;
const int ENABLE_PIN = 8;

const float MICROSTEPS = 16.0;
const float STEPS_PER_REV = 200.0 * MICROSTEPS;              // 3200
const float TWIST_GEAR = 60.0 / 20.0;                          // belt reduction
const float STEPS_PER_DEG = STEPS_PER_REV * TWIST_GEAR / 360.0; // ~26.7 -> 0.0375 deg/step
const float LEAD_MM = 8.0;
const float STEPS_PER_MM = STEPS_PER_REV / LEAD_MM;            // 400 -> 2.5 um/step

AccelStepper twist(AccelStepper::DRIVER, TWIST_STEP, TWIST_DIR);
AccelStepper slide(AccelStepper::DRIVER, SLIDE_STEP, SLIDE_DIR);

String buf;

void report() {
  Serial.print("OK ");
  Serial.print(twist.currentPosition() / STEPS_PER_DEG, 4);
  Serial.print(" ");
  Serial.println(slide.currentPosition() / STEPS_PER_MM, 4);
}

void runToTargets() {
  while (twist.distanceToGo() != 0 || slide.distanceToGo() != 0) {
    twist.run();
    slide.run();
  }
}

void handle(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;
  char c = cmd.charAt(0);
  String rest = cmd.substring(1);
  rest.trim();
  int sp = rest.indexOf(' ');
  float a = rest.substring(0, sp).toFloat();
  float b = sp > 0 ? rest.substring(sp + 1).toFloat() : 0;

  switch (c) {
    case 'M':
      twist.move(lround(a * STEPS_PER_DEG));
      slide.move(lround(b * STEPS_PER_MM));
      runToTargets(); report(); break;
    case 'G':
      twist.moveTo(lround(a * STEPS_PER_DEG));
      slide.moveTo(lround(b * STEPS_PER_MM));
      runToTargets(); report(); break;
    case 'Z':
      twist.setCurrentPosition(0); slide.setCurrentPosition(0); report(); break;
    case 'P':
      report(); break;
    case 'E':
      digitalWrite(ENABLE_PIN, a > 0.5 ? LOW : HIGH); report(); break;
    default:
      Serial.println("ERR unknown command");
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(ENABLE_PIN, OUTPUT);
  digitalWrite(ENABLE_PIN, LOW);         // drivers on
  twist.setMaxSpeed(1500); twist.setAcceleration(3000);
  slide.setMaxSpeed(2000); slide.setAcceleration(4000);
  Serial.println("TWISTRIG READY");
}

void loop() {
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n') { handle(buf); buf = ""; }
    else buf += ch;
  }
}
