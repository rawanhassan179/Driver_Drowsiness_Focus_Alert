/*
 * ================================================================
 *  Smart Driver Drowsiness Detection & Emergency Pull-Over System
 *  Arduino Uno firmware  (sketch.ino)
 * ================================================================
 *  Pins (half-size breadboard)
 *    D8  -> Piezo buzzer (+)                                   [tone()]
 *    D9  -> 220R -> RED LED 1   (Warning  / Left hazard)
 *    D10 -> 220R -> RED LED 2   (Emergency / Right hazard)
 *    D11 -> 220R -> GREEN LED   (System active / Driver awake)
 *    GND -> breadboard (-) rail -> all cathodes + buzzer (-)
 *
 *  Serial protocol @ 9600 baud (one ASCII char per command)
 *    '0' Normal   : GREEN solid ON, both reds OFF, buzzer OFF
 *    '1' Warning 1: green OFF, RED 1 flashes once  + 1 short beep  (every 1.5 s)
 *    '2' Warning 2: green OFF, RED 1 flashes twice + 2 quick beeps (every 1.0 s)
 *    '3' Critical : green OFF, RED 1 + RED 2 flash rapidly together
 *                   + continuous two-tone siren
 *    'H' Heartbeat: "Python is alive" (sent by main.py every 250 ms)
 *
 *  Fail-safe watchdog
 *    Arms only after the first 'H' (so typing 0/1/2/3 by hand in the
 *    Wokwi / IDE Serial Monitor still works). If heartbeats stop
 *    for > 2 s (Python crashed / laptop froze):
 *      - in Stage 3 -> STAY in Stage 3 (alarm is latched)
 *      - otherwise  -> GREEN blinks slowly = "LINK LOST"
 *
 *  Non-blocking (millis()) - a new command is obeyed in < 1 ms.
 * ================================================================
 */

// ---------------- Pin map ----------------
const uint8_t BUZZER_PIN = 8;
const uint8_t RED1_PIN   = 9;    // warning / left hazard
const uint8_t RED2_PIN   = 10;   // emergency / right hazard
const uint8_t GREEN_PIN  = 11;   // system active (digitalWrite only: tone() owns Timer2 PWM on D11)

// ---------------- Timing / sound constants ----------------
const unsigned long LINK_TIMEOUT_MS = 2000;

const unsigned int  STAGE1_FREQ_HZ = 2000;
const unsigned long STAGE1_PERIOD  = 1500;
const unsigned long STAGE1_BEEP_MS = 150;

const unsigned int  STAGE2_FREQ_HZ = 2500;
const unsigned long STAGE2_PERIOD  = 1000;
const unsigned long STAGE2_BEEP_MS = 120;   // beep 1: 0-120 ms
const unsigned long STAGE2_GAP_MS  = 100;   // beep 2: 220-340 ms

const unsigned int  SIREN_LOW_HZ   = 1000;
const unsigned int  SIREN_HIGH_HZ  = 1800;
const unsigned long SIREN_HALF_MS  = 300;   // switch tone every 300 ms
const unsigned long FLASH_HALF_MS  = 150;   // reds flash ~3.3 Hz = "rapid"

// ---------------- State ----------------
char          stage         = '0';
unsigned long stageStartMs  = 0;
unsigned long lastHeartbeat = 0;
bool          watchdogArmed = false;
unsigned int  currentFreq   = 0;

// ---------------- Low-level helpers ----------------
void setBuzzer(unsigned int freq) {          // touch Timer2 only when the tone changes
  if (freq == currentFreq) return;
  currentFreq = freq;
  if (freq == 0) noTone(BUZZER_PIN);
  else           tone(BUZZER_PIN, freq);
}

void setLeds(bool red1, bool red2, bool green) {
  digitalWrite(RED1_PIN,  red1  ? HIGH : LOW);
  digitalWrite(RED2_PIN,  red2  ? HIGH : LOW);
  digitalWrite(GREEN_PIN, green ? HIGH : LOW);
}

void allOff() {
  setBuzzer(0);
  setLeds(false, false, false);
}

// ---------------- Serial input ----------------
void readSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == 'H') {
      lastHeartbeat = millis();
      watchdogArmed = true;
      continue;
    }
    if (c >= '0' && c <= '3') {
      lastHeartbeat = millis();
      if (c != stage) {
        stage        = c;
        stageStartMs = millis();
        allOff();
        Serial.print(F("ACK:"));
        Serial.println(stage);
      }
    }
  }
}

// ---------------- Stage patterns (t = ms since stage started) ----------------
void runStage0() {
  setBuzzer(0);
  setLeds(false, false, true);               // green solid = driver awake
}

void runStage1(unsigned long t) {
  bool on = (t % STAGE1_PERIOD) < STAGE1_BEEP_MS;
  setBuzzer(on ? STAGE1_FREQ_HZ : 0);
  setLeds(on, false, false);
}

void runStage2(unsigned long t) {
  unsigned long p  = t % STAGE2_PERIOD;
  unsigned long b2 = STAGE2_BEEP_MS + STAGE2_GAP_MS;
  bool on = (p < STAGE2_BEEP_MS) || (p >= b2 && p < b2 + STAGE2_BEEP_MS);
  setBuzzer(on ? STAGE2_FREQ_HZ : 0);
  setLeds(on, false, false);
}

void runStage3(unsigned long t) {
  bool high  = ((t / SIREN_HALF_MS) % 2) == 0;
  bool flash = ((t / FLASH_HALF_MS) % 2) == 0;
  setBuzzer(high ? SIREN_HIGH_HZ : SIREN_LOW_HZ);  // never silent = continuous
  setLeds(flash, flash, false);                    // both reds together
}

void runLinkLost(unsigned long now) {
  setBuzzer(0);
  setLeds(false, false, ((now / 500) % 2) == 0);   // slow green blink
}

// ---------------- Arduino entry points ----------------
void setup() {
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(RED1_PIN,   OUTPUT);
  pinMode(RED2_PIN,   OUTPUT);
  pinMode(GREEN_PIN,  OUTPUT);
  Serial.begin(9600);

  // Power-on self test: all 3 LEDs + short chirp
  setLeds(true, true, true);
  tone(BUZZER_PIN, 1500, 120);
  delay(300);
  allOff();

  stageStartMs = millis();
  Serial.println(F("READY"));
}

void loop() {
  readSerial();
  unsigned long now = millis();

  if (watchdogArmed && (now - lastHeartbeat > LINK_TIMEOUT_MS) && stage != '3') {
    runLinkLost(now);
    return;
  }

  unsigned long t = now - stageStartMs;
  switch (stage) {
    case '1': runStage1(t); break;
    case '2': runStage2(t); break;
    case '3': runStage3(t); break;   // latched until Python sends '0' (after RESET)
    default:  runStage0();  break;
  }
}
