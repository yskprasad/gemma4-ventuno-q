// Shows what the "Hey Dysk" voice assistant is doing on the 13 x 8 LED matrix.
// The Linux side calls voice_state(n) on every change and every few seconds; without news for 20 s the matrix goes dark.
#include <Arduino_LED_Matrix.h>
#include <Arduino_RouterBridge.h>

enum { OFF, READY, LISTENING, THINKING, SPEAKING, DONE, NOT_HEARD, FAILED };
const int W = 13, H = 8;
Arduino_LED_Matrix matrix;
volatile int state = OFF;
volatile unsigned long changed = 0, heard = 0;
uint8_t px[H * W];      // brightness 0 to 7

bool voice_state(int s) {
  if (s != state) { state = s; changed = millis(); }
  heard = millis();
  return true;
}
void dot(int x, int y, int v) { if (x >= 0 && x < W && y >= 0 && y < H) px[y * W + x] = constrain(v, 0, 7); }
void picture(const char *const rows[H], int v) { for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if (rows[y][x] == '#') dot(x, y, v); }

const char *const CHECK[H] = {"             ", "          ## ", "         ##  ", "  ##    ##   ", "   ##  ##    ", "    ####     ", "     ##      ", "             "};
const char *const QUESTION[H] = {"    ####     ", "   ##  ##    ", "       ##    ", "      ##     ", "     ##      ", "             ", "     ##      ", "             "};
const char *const CROSS[H] = {"             ", "   ##   ##   ", "    ## ##    ", "     ###     ", "     ###     ", "    ## ##    ", "   ##   ##   ", "             "};

void setup() {
  matrix.begin();
  matrix.setGrayscaleBits(3);
  matrix.clear();
  Bridge.begin();
  Bridge.provide("voice_state", voice_state);
}

void loop() {
  unsigned long now = millis(); int s = state; float t = (now - changed) / 1000.0f;
  if (now - heard > 20000) s = OFF;
  if ((s == DONE || s == NOT_HEARD || s == FAILED) && t > 2.5f) s = READY;
  memset(px, 0, sizeof(px));
  if (s == READY) {                                  // one faint dot, slowly breathing
    dot(6, 4, 1 + (int)(1.5f + 1.5f * sinf(t * 1.6f)) / 2);
  } else if (s == LISTENING) {                       // rings spreading from the middle
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
      float d = sqrtf((x - 6) * (x - 6) + (y - 3.5f) * (y - 3.5f) * 1.6f), w = sinf(d * 1.3f - t * 7.0f);
      dot(x, y, w > 0 ? (int)(w * 7.0f) : 0);
    }
  } else if (s == THINKING) {                        // a comet going back and forth
    float p = 6.0f + 6.0f * sinf(t * 3.5f);
    for (int x = 0; x < W; x++) { int v = 7 - (int)(fabsf(x - p) * 2.2f); if (v > 0) { dot(x, 3, v); dot(x, 4, v); } }
  } else if (s == SPEAKING) {                        // moving sound bars
    for (int x = 0; x < W; x += 2) {
      int h = 1 + (int)(1.6f + 1.6f * sinf(t * 9.0f + x * 1.7f) * sinf(t * 3.1f + x * 0.6f));
      for (int k = 0; k < h; k++) { dot(x, 3 - k, 6); dot(x, 4 + k, 6); }
    }
  } else if (s == DONE) picture(CHECK, 6);
  else if (s == NOT_HEARD) picture(QUESTION, 6);
  else if (s == FAILED) picture(CROSS, 6);
  matrix.draw(px);
  delay(40);
}
