// Turntable for C1 Viewer. Arduino Uno R4 (Minima or WiFi) and a 180-degree servo.
// Servo signal: pin 9. Servo power: a separate 5 V supply, with its ground joined
// to an Arduino GND pin.
//
// Commands, one per line:  ID      -> replies "C1TURN 1"
//                          A 90.0  -> turns to 90 degrees, then replies "OK 90.0"
#include <Servo.h>

const int SERVO_PIN = 9;

// Pulse lengths for 0 and 180 degrees. If the servo buzzes or strains at an end,
// bring these closer together. If it turns less than 180 degrees, spread them
// apart a little at a time.
const int MIN_US = 544;
const int MAX_US = 2400;

const float DEGREES_PER_SECOND = 45.0;

Servo servo;
float servoDegrees = 90.0;
char lineText[24];
byte lineLength = 0;

void setServo(float degrees) {
  servo.writeMicroseconds(MIN_US + (int)(degrees / 180.0 * (MAX_US - MIN_US) + 0.5));
}

void turnTo(float target) {
  if (target < 0) target = 0;
  if (target > 180) target = 180;
  if (!servo.attached()) {  // nothing moves until the app asks
    servo.attach(SERVO_PIN);
    setServo(servoDegrees);
    delay(700);
  }
  const float stepSize = DEGREES_PER_SECOND * 0.01;
  while (servoDegrees != target) {
    float gap = target - servoDegrees;
    if (gap > stepSize) servoDegrees += stepSize;
    else if (gap < -stepSize) servoDegrees -= stepSize;
    else servoDegrees = target;
    setServo(servoDegrees);
    delay(10);
  }
}

void handleLine() {
  if (strcmp(lineText, "ID") == 0) {
    Serial.println("C1TURN 1");
  } else if (lineText[0] == 'A' && lineText[1] == ' ') {
    turnTo(atof(lineText + 2));
    Serial.print("OK ");
    Serial.println(servoDegrees, 1);
  }
}

void setup() {
  Serial.begin(115200);
}

void loop() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      lineText[lineLength] = '\0';
      if (lineLength > 0) handleLine();
      lineLength = 0;
    } else if (lineLength < sizeof(lineText) - 1) {
      lineText[lineLength++] = c;
    }
  }
}
