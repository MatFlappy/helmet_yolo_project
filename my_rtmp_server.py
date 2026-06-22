# my_rtmp_server.py - Простой RTMP сервер на Python

import socket
import threading
import time

print("="*50)
print("🚁 RTMP СЕРВЕР ЗАПУЩЕН")
print("="*50)
print("Сервер слушает порт: 1935")
print("RTMP URL: rtmp://192.168.0.105:1935/live/stream")
print("="*50)
print("Нажмите Ctrl+C для остановки")
print("="*50)

# Простой TCP сервер для проверки
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind(('0.0.0.0', 1935))
server.listen(5)

print("✅ Сервер запущен и ждет подключений...")

while True:
    try:
        client, addr = server.accept()
        print(f"📡 Подключение от: {addr}")
        client.send(b"RTMP/1.0 200 OK\r\n\r\n")
        client.close()
    except KeyboardInterrupt:
        print("\n⏹ Сервер остановлен")
        break
    except Exception as e:
        print(f"Ошибка: {e}")

server.close()