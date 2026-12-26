@echo off
rem Starts training in the running vision container, with the parts in your settings.
curl -X POST "http://localhost:8000/train/start?epochs=10&batch_size=48&dataset=ldview"
pause
