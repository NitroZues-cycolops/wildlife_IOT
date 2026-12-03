#include <ESP8266WiFi.h>
#include <ESP8266HTTPClient.h>
#include <WiFiClient.h>

const char* WIFI_SSID  = "Name";
const char* WIFI_PASS  = "password";
const char* SERVER_URL = "http://laptop-ip:8000/motion";  // laptop IP from ipconfig

const int PIR_PIN = 14;   // D5
const int LED_PIN = 12;   // D6
const unsigned long PIR_WARMUP_MS = 30000;
const unsigned long COOLDOWN_MS   = 5000;

unsigned long lastTrigger = 0;

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("# Connecting");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();
  Serial.print("# IP: ");
  Serial.println(WiFi.localIP());
}

void sendMotion() {
  WiFiClient client;
  HTTPClient http;
  http.setTimeout(5000);
  http.begin(client, SERVER_URL);
  http.addHeader("Content-Type", "application/json");
  int code = http.POST("{\"event\":\"motion\"}");
  Serial.print("# HTTP ");
  Serial.println(code);
  http.end();
}

bool lastPir = LOW;

void setup() {
  Serial.begin(115200);
  pinMode(PIR_PIN, INPUT);
  pinMode(LED_PIN, OUTPUT);
  connectWifi();
  delay(PIR_WARMUP_MS);
  lastTrigger = millis() - COOLDOWN_MS;
  Serial.println("# READY");
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    connectWifi();
  }
  bool pir = digitalRead(PIR_PIN);
  if (pir == HIGH && lastPir == LOW && millis() - lastTrigger >= COOLDOWN_MS) {
    lastTrigger = millis();
    digitalWrite(LED_PIN, HIGH);
    Serial.println("# MOTION");
    sendMotion();
    delay(300);                    // keep the LED on long enough to see
    digitalWrite(LED_PIN, LOW);
  }
  lastPir = pir;                   // remember state, so only LOW to HIGH counts
  delay(50);
}
