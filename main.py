import cv2
import numpy as np
import RPi.GPIO as GPIO
from picamera2 import Picamera2
import time
import csv

# --- MOTOR SETUP ---
GPIO.setwarnings(False)
GPIO.setmode(GPIO.BCM)
# Left Motor
ENA, IN1, IN2 = 12, 23, 24
# Right Motor
ENB, IN3, IN4 = 13, 17, 27

GPIO.setup([IN1, IN2, ENA, IN3, IN4, ENB], GPIO.OUT)
pwmA = GPIO.PWM(ENA, 1000) 
pwmB = GPIO.PWM(ENB, 1000)
pwmA.start(0)
pwmB.start(0)

# --- GLOBAL PID & HYSTERESIS VARIABLES ---
last_error = 0
integral = 0
left_motor_pivoting = False
right_motor_pivoting = False

# --- CAMERA SETUP ---
picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"format": "RGB888", "size": (160, 120)})
picam2.configure(config)
picam2.start()

def get_line_error():
    """Captures frame and calculates horizontal error from center."""
    frame = picam2.capture_array()
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    
    # Focus on the bottom-middle of the view
    roi = gray[75:115, 0:160]  
    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    debug_view = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
    cam_center = 80 

    M = cv2.moments(thresh)
    pixel_count = M['m00'] / 255  

    cv2.line(debug_view, (cam_center, 0), (cam_center, 40), (0, 0, 255), 1)

    error = None
    # 1. Check for Finish Line (Large dark mass)
    if pixel_count > 10000:
        error = "FINISH"
    # 2. Check for Line
    elif pixel_count > 400:
        cx = int(M['m10'] / M['m00'])
        cv2.circle(debug_view, (cx, 20), 5, (0, 255, 0), -1) 
        error = cx - cam_center
    
    cv2.imshow("Camera View (Binary)", debug_view)
    return error

def move_robot(error, searching=False):
    global last_error, integral, left_motor_pivoting, right_motor_pivoting
    
    # --- TUNING PARAMETERS ---
    Kp, Ki, Kd = 6, 0.02, 3.5
    base_speed = 15 if searching else 40
    
    # HYSTERESIS THRESHOLDS
    # T_HIGH: Power level where motor triggers reverse
    # T_LOW: Power level where motor returns to forward
    T_HIGH = 55  
    T_LOW = 20   

    # --- PID CALCULATION ---
    integral += error
    # Anti-windup: limit the integral to prevent runaway speed
    integral = max(-500, min(500, integral))
    
    derivative = error - last_error
    steering = (error * Kp) + (integral * Ki) + (derivative * Kd)
    
    if not searching:
        last_error = error 

    left_pwr = base_speed + steering
    right_pwr = base_speed - steering

    # --- LEFT MOTOR HYSTERESIS ---
    if left_pwr < -T_HIGH:
        left_motor_pivoting = True
    elif left_pwr > -T_LOW:
        left_motor_pivoting = False

    # --- RIGHT MOTOR HYSTERESIS ---
    if right_pwr < -T_HIGH:
        right_motor_pivoting = True
    elif right_pwr > -T_LOW:
        right_motor_pivoting = False

    # --- EXECUTE MOTOR DIRECTION ---
    # Left Motor
    if left_motor_pivoting:
        GPIO.output(IN1, GPIO.HIGH); GPIO.output(IN2, GPIO.LOW) # Reverse
    else:
        GPIO.output(IN1, GPIO.LOW); GPIO.output(IN2, GPIO.HIGH) # Forward

    # Right Motor
    if right_motor_pivoting:
        GPIO.output(IN3, GPIO.HIGH); GPIO.output(IN4, GPIO.LOW) # Reverse
    else:
        GPIO.output(IN3, GPIO.LOW); GPIO.output(IN4, GPIO.HIGH) # Forward

    # Apply absolute power (clamped 0-100)
    pwmA.ChangeDutyCycle(max(0, min(100, abs(left_pwr))))
    pwmB.ChangeDutyCycle(max(0, min(100, abs(right_pwr))))
    
    return left_pwr, right_pwr

def stop_motors():
    GPIO.output([IN1, IN2, IN3, IN4], GPIO.LOW)
    pwmA.ChangeDutyCycle(0); pwmB.ChangeDutyCycle(0)

# --- PRE-START SETUP ---
log_file = open("robot_tuning_log.csv", mode="w", newline="")
log_writer = csv.writer(log_file)
log_writer.writerow(["Time", "Error", "L_Motor", "R_Motor"])

print("Systems Online. Hysteresis Logic Active.")
input(">>> Place robot on track and press ENTER to start! <<<")

# --- MAIN LOOP ---
try:
    start_time = time.time()
    while True:
        result = get_line_error()
        status_img = np.zeros((180, 400, 3), dtype="uint8")

        if result == "FINISH":
            print("Finish line detected!")
            stop_motors()
            break 
        
        elif result is not None:
            # NORMAL TRACKING
            l_pwr, r_pwr = move_robot(result)
            msg, clr = f"Error: {result}", (0, 255, 0) # Green
        
        else:
            # LINE LOST - Pivot search based on last known error
            search_val = 60 if last_error > 0 else -60
            l_pwr, r_pwr = move_robot(search_val, searching=True)
            msg, clr = "LOST: SEARCHING...", (0, 165, 255) # Orange

        # --- DASHBOARD LOGIC ---
        cv2.putText(status_img, msg, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, clr, 2)
        cv2.putText(status_img, f"L-Motor: {l_pwr:.1f}%", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(status_img, f"R-Motor: {r_pwr:.1f}%", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Logging
        elapsed = time.time() - start_time
        log_writer.writerow([round(elapsed, 2), result, round(l_pwr,1), round(r_pwr,1)])
        
        cv2.imshow("Robot Dashboard", status_img)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

except KeyboardInterrupt:
    print("\nStopped by User.")
finally:
    log_file.close()
    stop_motors()
    pwmA.stop(); pwmB.stop()
    picam2.stop()
    GPIO.cleanup()
    cv2.destroyAllWindows()
