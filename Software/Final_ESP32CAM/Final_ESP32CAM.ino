#include "esp_camera.h"
#include <WiFi.h>
#include "esp_http_server.h"

// ─── Access Point credentials ────────────────────────────────────
const char* ap_ssid     = "RailwayInspector";
const char* ap_password = "crack1234";

// ─── Camera pins (AI-Thinker) ────────────────────────────────────
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// ─── Motor pins ──────────────────────────────────────────────────
#define IN1  12
#define IN2  13
#define IN3   2
#define IN4   3    // GPIO16 avoided — PSRAM conflict fix
#define ENA   4

// ─── IR sensor pins ──────────────────────────────────────────────
#define IR_LEFT  14
#define IR_RIGHT 15

// ─── State ───────────────────────────────────────────────────────
bool autoRunning   = false;
bool crackDetected = false;
bool streaming     = false;

httpd_handle_t server_httpd = NULL;

// ─── Camera init ─────────────────────────────────────────────────
void initCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size   = FRAMESIZE_VGA;
  config.jpeg_quality = 10;
  config.fb_count     = 1;
  config.fb_location  = CAMERA_FB_IN_DRAM;  // avoids PSRAM/GPIO16 conflict

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init FAILED: 0x%x\n", err);
  } else {
    Serial.println("Camera ready.");
  }
}

// ─── Motor helpers ───────────────────────────────────────────────
// NOTE: IN3/IN4 are flipped relative to IN1/IN2 because the right-side
// motors are physically mounted in the opposite orientation on the chassis.
// This makes all 4 wheels turn in the same real-world direction.
void motorsForward() {
  analogWrite(ENA, 100);
  digitalWrite(IN1, HIGH); digitalWrite(IN2, LOW);   // Left  side → forward
  digitalWrite(IN3, HIGH);  digitalWrite(IN4, LOW);  // Right side → forward (flipped)
}
void motorsStop() {
  analogWrite(ENA, 0);
  digitalWrite(IN1, LOW); digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW); digitalWrite(IN4, LOW);
}
void motorsBackward() {
  analogWrite(ENA, 100);
  digitalWrite(IN1, LOW);  digitalWrite(IN2, HIGH);  // Left  side → backward
  digitalWrite(IN3, LOW); digitalWrite(IN4, HIGH);   // Right side → backward (flipped)
}

// ─── HTTP: single photo capture ───────────────────────────────────
esp_err_t capture_handler(httpd_req_t* req) {
  digitalWrite(4, HIGH);
  delay(80);
  camera_fb_t* fb = esp_camera_fb_get();
  digitalWrite(4, LOW);

  if (!fb) {
    Serial.println("Capture failed.");
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }
  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Content-Disposition", "attachment; filename=crack.jpg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_send(req, (const char*)fb->buf, fb->len);
  esp_camera_fb_return(fb);
  Serial.println("Photo sent.");
  return ESP_OK;
}

// ─── HTTP: MJPEG live stream ─────────────────────────────────────
// Streams multipart JPEG frames continuously until client disconnects
esp_err_t stream_handler(httpd_req_t* req) {
  camera_fb_t* fb = NULL;
  esp_err_t res = ESP_OK;

  // MJPEG boundary header
  res = httpd_resp_set_type(req, "multipart/x-mixed-replace;boundary=frame");
  if (res != ESP_OK) return res;
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-cache");

  streaming = true;
  Serial.println("Stream started.");

  while (streaming) {
    fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("Frame capture failed, stopping stream.");
      res = ESP_FAIL;
      break;
    }

    // Send MJPEG part header
    char part_buf[128];
    size_t hlen = snprintf(part_buf, sizeof(part_buf),
      "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n",
      fb->len);

    res = httpd_resp_send_chunk(req, part_buf, hlen);
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, "\r\n", 2);
    }
    esp_camera_fb_return(fb);

    if (res != ESP_OK) break;  // client disconnected
    delay(80);  // ~12 fps — increase delay to reduce fps if laggy
  }

  streaming = false;
  Serial.println("Stream stopped.");
  return res;
}

// ─── HTTP: commands ──────────────────────────────────────────────
esp_err_t cmd_handler(httpd_req_t* req) {
  char buf[32];
  int ret = httpd_req_recv(req, buf, sizeof(buf) - 1);
  if (ret <= 0) { httpd_resp_send_500(req); return ESP_FAIL; }
  buf[ret] = '\0';
  String cmd = String(buf);
  cmd.trim();

  Serial.println("CMD: " + cmd);

  if      (cmd == "start")      { autoRunning = true; crackDetected = false; }
  else if (cmd == "stop")       { autoRunning = false; motorsStop(); }
  else if (cmd == "forward")    { if (!autoRunning) motorsForward(); }
  else if (cmd == "backward")   { if (!autoRunning) motorsBackward(); }
  else if (cmd == "brake")      { if (!autoRunning) motorsStop(); }
  else if (cmd == "streamoff")  { streaming = false; }  // signal stream loop to stop

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_sendstr(req, "OK");
  return ESP_OK;
}

// ─── HTTP: status ────────────────────────────────────────────────
esp_err_t status_handler(httpd_req_t* req) {
  char json[160];
  snprintf(json, sizeof(json),
    "{\"autoRunning\":%s,\"crackDetected\":%s,\"streaming\":%s}",
    autoRunning   ? "true" : "false",
    crackDetected ? "true" : "false",
    streaming     ? "true" : "false");
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_sendstr(req, json);
  return ESP_OK;
}

// ─── Start HTTP server ───────────────────────────────────────────
void startServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  // Increase stack size so stream handler doesn't overflow
  config.stack_size = 8192;

  if (httpd_start(&server_httpd, &config) == ESP_OK) {
    httpd_uri_t capture_uri = { "/capture", HTTP_GET,  capture_handler, NULL };
    httpd_uri_t stream_uri  = { "/stream",  HTTP_GET,  stream_handler,  NULL };
    httpd_uri_t cmd_uri     = { "/cmd",     HTTP_POST, cmd_handler,     NULL };
    httpd_uri_t status_uri  = { "/status",  HTTP_GET,  status_handler,  NULL };
    httpd_register_uri_handler(server_httpd, &capture_uri);
    httpd_register_uri_handler(server_httpd, &stream_uri);
    httpd_register_uri_handler(server_httpd, &cmd_uri);
    httpd_register_uri_handler(server_httpd, &status_uri);
    Serial.println("HTTP server started.");
  }
}

// ─── Setup ───────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  delay(500);

  // 1 — Motors
  pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT);
  pinMode(IN3, OUTPUT); pinMode(IN4, OUTPUT);
  pinMode(ENA, OUTPUT);
  motorsStop();

  // 2 — IR sensors
  pinMode(IR_LEFT,  INPUT);
  pinMode(IR_RIGHT, INPUT);

  // 3 — Flash LED
  pinMode(4, OUTPUT);
  digitalWrite(4, LOW);

  // 4 — WiFi AP first (before camera — prevents crash)
  WiFi.mode(WIFI_AP);
  WiFi.softAP(ap_ssid, ap_password);
  Serial.println("AP started — IP: " + WiFi.softAPIP().toString());
  Serial.println("SSID: " + String(ap_ssid) + "  Pass: " + String(ap_password));

  // 5 — Camera after WiFi
  initCamera();

  // 6 — HTTP server
  startServer();

  Serial.println("=== System ready. Open http://192.168.4.1 ===");
}

// ─── Main loop ───────────────────────────────────────────────────
// IR sensor behavior (FC-51 / TCRT5000):
//   HIGH = surface detected (IR reflected back)  → keep moving
//   LOW  = no surface / gap / crack detected     → STOP
void loop() {
  if (autoRunning && !crackDetected) {

    bool leftDetecting  = (digitalRead(IR_LEFT)  == HIGH); // HIGH = surface found
    bool rightDetecting = (digitalRead(IR_RIGHT) == HIGH); // HIGH = surface found

    // Car moves only when BOTH sensors detect the track
    // Stops when ANY ONE sensor loses the track
    if (!leftDetecting || !rightDetecting) {
      motorsStop();
      crackDetected = true;
      autoRunning   = false;
      Serial.println("⚠ GAP DETECTED — car stopped.");
    } else {
      motorsForward();
    }
  }
  delay(20);
}
