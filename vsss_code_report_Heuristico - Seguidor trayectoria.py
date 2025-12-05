# librerias
import cv2
import numpy as np
import socket
import time
import math
import os
import pandas as pd

# Clase para el sistema de visión
class Vision:
    def __init__(self, camera_index=1, frame_width=1280, frame_height=720):
        self.contador = 0

        self.camera_name = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.cap = None
        self.cancha_pts = None
        self._abrir_camara()

        self.aliados = []
        self.rivales = []
        self.bola = None
        self.ultimo_frame = None

        self.sat_factor = 1
        self.cont_factor = 1

        # Definir uniformes por robot
        self.robots_config = {
            "robot1": ("azul_cielo", "rojo"), #Delantero
        }
        
        # Variable para almacenar el ángulo anterior para el suavizado
        self.angulo_anterior = {}

        self.colores_aliados = ['azul_marino']
        self.colores_equipo = {
            'amarillo': ((0, 10, 0), (30, 180, 255)),
            'azul_marino': ((100, 120, 60), (120, 255, 255))
        }

        self.colores_orientacion = {
            'rojo': ((130, 120, 45), (179, 255, 255)),
            'verde_claro': ((51, 75, 123), (92, 255, 255)),
            'azul_cielo': ((85, 120, 45), (100, 255, 255)),
            'purpura': ((110, 80, 120), (130, 255, 255))
        }

        self.color_bola = {
            "lower": np.array([0, 120, 45]),
            "upper": np.array([60, 255, 255])
        }

    def _abrir_camara(self):
        """Intenta abrir la cámara en bucle hasta que se logre."""
        while True:
            self.cap = cv2.VideoCapture(self.camera_name,cv2.CAP_DSHOW)
            if self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
                self.cap.set(cv2.CAP_PROP_FPS, 60)
                print("FPS:", self.cap.get(cv2.CAP_PROP_FPS))
                print("✅ Cámara abierta correctamente.")
                break
            else:
                print("⚠️ No se pudo abrir la cámara. Reintentando en 1s...")
                if self.cap:
                    self.cap.release()
                time.sleep(1)

    def aplicar_roi_poligonal(self, frame):
        if self.cancha_pts is None:
            return frame  # si no hay ROI, devuelve el frame original

        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [self.cancha_pts], 255)
        frame_roi = cv2.bitwise_and(frame, frame, mask=mask)
        return frame_roi

    def obtener_frame(self):
        if self.cap is None or not self.cap.isOpened():
            print("⚠️ Cámara desconectada. Intentando reabrir...")
            self._abrir_camara()
        ret, frame = self.cap.read()
        
        if not ret:
            print("⚠️ Error al leer frame. Reintentando...")
            self._abrir_camara()
            return None
        return frame
    
    def ajustar_saturacion(self, hsv, factor):
        """
        Aumenta la saturación para resaltar colores como el amarillo.
        factor > 1.0 aumenta saturación, factor < 1.0 la reduce.
        """
        h, s, v = cv2.split(hsv)
        s = np.clip(s * factor, 0, 255).astype(np.uint8)
        return cv2.merge((h, s, v))

    def ajustar_contraste(self, frame, alpha, beta=0):
        """
        Ajusta el contraste del frame en BGR.
        alpha > 1.0 aumenta contraste, < 1.0 lo reduce.
        beta ajusta brillo (0 = sin cambio).
        """
        return cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)    
    
    def procesar_frame(self):
        frame = self.obtener_frame()
        self.contador += 1

        if frame is None:
            return
        
        frame = self.aplicar_roi_poligonal(frame)

        # Convertir a HSV
        frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Ajustar saturación
        frame_hsv = self.ajustar_saturacion(frame_hsv, factor=self.sat_factor)

        self.aliados, self.rivales, self.bola, self.angulos = self.detectar_posiciones(frame_hsv)
        self.ultimo_frame = frame

    def detectar_posiciones(self, frame):
        # Diccionario temporal {robot_id: {"centro":..., "angulo":...}}
        aliados_dict = {}
        rivales = []
        bola = self.detectar_bola(frame)
        tags_detectadas = self.detectar_tags(frame)

        for tag in tags_detectadas:
            if tag["color"] in self.colores_aliados and "robot_id" in tag:
                aliados_dict[tag["robot_id"]] = {
                    "centro": tag["centro"],
                    "angulo": tag["angulo"]
                }
            else:
                rivales.append(tag["centro"])

        # Ordenar aliados en listas fijas (robot1 → robot2 → robot3)
        aliados = []
        angulos_aliados = []
        for robot_id in ["robot1"]:
            if robot_id in aliados_dict:
                aliados.append(aliados_dict[robot_id]["centro"])
                angulos_aliados.append(aliados_dict[robot_id]["angulo"])
            else:
                aliados.append(None)  # No detectado
                angulos_aliados.append(None)
        return aliados, rivales, bola, angulos_aliados
    
    def detectar_tags(self, hsv):
        rectangulos = self.detectar_formas(hsv, self.colores_equipo, tipo='rectangulo')
        cuadros = self.detectar_formas(hsv, self.colores_orientacion, tipo='cuadro')

        tags_detectados = []

        for color_rect, centro_rect in rectangulos:
            # Buscar los dos cuadros más cercanos
            cuadros_cercanos = sorted(cuadros, key=lambda c: self.distancia(centro_rect, c[1]))[:2]

            if len(cuadros_cercanos) < 2:
                continue  # no hay orientación

            # Colores de los cuadros detectados
            colores_detectados = {cuadros_cercanos[0][0], cuadros_cercanos[1][0]}

            # Identificar qué robot es
            robot_id = None
            for rid, colores_robot in self.robots_config.items():
                if set(colores_robot) == colores_detectados:
                    robot_id = rid
                    break

            if robot_id is None:
                continue  # no coincide con ninguno definido

            # Calcular ángulo
            p1, p2 = cuadros_cercanos[0][1], cuadros_cercanos[1][1]
            punto_medio = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2) # Punto entre cuadros chicos
            dx, dy = punto_medio[0] - centro_rect[0], punto_medio[1] - centro_rect[1]
            angulo_deg = (math.degrees(math.atan2(dy, dx)) + 360) % 360
            angulo_final = angulo_deg
            self.angulo_anterior[robot_id] = angulo_final

            centro_rect = (
                int((centro_rect[0] + punto_medio[0]) / 2),
                int((centro_rect[1] + punto_medio[1]) / 2)
            )

            tags_detectados.append({
                "color": color_rect,
                "centro": centro_rect,
                "angulo": angulo_final,
                "robot_id": robot_id
            })

        return tags_detectados

    def detectar_formas(self, hsv, colores, tipo='cuadro'):
        encontrados = []
        kernel = np.ones((3, 3), np.uint8)

        for nombre, (lower, upper) in colores.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contornos:
                area = cv2.contourArea(cnt)
                if tipo == 'cuadro' and (area < 50 or area > 800):
                    continue
                if tipo == 'rectangulo' and (area < 350 or area > 2000):
                    continue
                M = cv2.moments(cnt)
                if M["m00"] == 0:
                    continue
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                encontrados.append((nombre, (cx, cy)))

        return encontrados
    
    def detectar_bola(self, frame_hsv):
        mascara = cv2.inRange(frame_hsv, self.color_bola["lower"], self.color_bola["upper"])
        kernel = np.ones((5, 5), np.uint8)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_DILATE, kernel)
        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contornos:
            contorno_principal = max(contornos, key=cv2.contourArea)
            area = cv2.contourArea(contorno_principal)
            if area > 100:
                M = cv2.moments(contorno_principal)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    return (cx, cy)
        return None

    def distancia(self, p1, p2):
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def liberar(self):
        self.cap.release()

# Lista para almacenar los valores de delta_deg
delta_deg_values = []

# Clase para control de movimiento y comunicación
class Movimiento:
    def __init__(self, ips_robots, porteria_rival=(1000, 380), porteria_aliada=(280, 360),possession_dist=45):
        self.ips = ips_robots
        self.sockets = [self._crear_socket(ip) for ip in ips_robots]

        # memorias por robot
        self.error_theta_integral = 0
        self.error_distancia_integral = 0
        self.error_prev = 0
        self.estado_trayectoria = "p1"
        
    def _crear_socket(self, ip):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        return (s, ip)

    def _normalizar_ang(self, ang):
        return (ang + 360) % 360

    def _delta_ang(self, ang_objetivo, ang_actual):
        return (ang_objetivo - ang_actual + 180) % 360 - 180

    def _clamp(self, val, vmin=-100, vmax=100):
        return max(vmin, min(vmax, int(val)))

    def punto_alcanzado(self, pos, punto):
            xr, yr = pos
            xp, yp = punto
            dx, dy = xp - xr, yp - yr
            distancia = math.sqrt((dx**2)+(dy**2))
            if distancia < 50:
                return True
            else:
                return False
    
    def angulo_hacia_pelota(self, aliados, bola, angulos):
        if bola is None:
            return 0

        for i, pos in enumerate(aliados):
            if pos is None:
                return 0

            xr, yr = pos
            xb, yb = bola
            dx, dy = xb - xr, yb - yr

            ang_pelota = self._normalizar_ang(math.degrees(math.atan2(dy, dx)))
            ang_robot = self._normalizar_ang(angulos[i])
            delta = self._delta_ang(ang_pelota, ang_robot)

            # Guardar el valor de delta_deg en la lista
            delta_deg_values.append(delta)

        return delta
    
    # Función para exportar los datos a Excel
    def exportar_a_excel(self, archivo_salida="errores_angulares.xlsx"):
        # Crear un DataFrame a partir de la lista de errores
        df = pd.DataFrame(delta_deg_values, columns=["Error Ángulo (°)"])
        # Exportar el DataFrame a un archivo Excel
        df.to_excel(archivo_salida, index=False, engine='openpyxl')
        print(f"Datos exportados a {archivo_salida}")

    def calcular_movimiento(self, aliados, rivales, bola, angulos, estado, estado_especial, p1, p2):
        comandos = []
        ATACANTE_ID = 0

        if estado == "jugando":
            for i, pos in enumerate(aliados):
                if pos is None:
                    comandos.append(None)
                    continue

                robot_id = f"robot{i+1}"

                # ---------------------------
                # CASO ATACANTE (robot1)
                # ---------------------------
                if i == ATACANTE_ID:
                    if bola is None or angulos[i] is None:
                        comandos.append((robot_id, 0, 0))
                        continue

                    xr, yr = pos


                    if p1 is None or p2 is None:
                        delta_deg = self.angulo_hacia_pelota(aliados, bola, angulos)
                        print(delta_deg)
                        continue

                    # Seguimiento de trayectorias
                    xp1, yp1 = p1
                    xp2, yp2 = p2

                    if self.estado_trayectoria == "p1":
                        bola = p1
                        self.estado_trayectoria = "p2" if self.punto_alcanzado(pos, p1) else "p1"
                    elif self.estado_trayectoria == "p2":
                        bola = p2
                        self.estado_trayectoria = "p3" if self.punto_alcanzado(pos, p2) else "p2"

                    delta_deg = self.angulo_hacia_pelota(aliados, bola, angulos)
                    print(delta_deg)

                # ---------------------------
                # GENERAR VELOCIDADES
                # ---------------------------

                # --- PID ANGULAR --- 0.4,0.01,0
                Kp_teta = 0.3    
                Ki_teta = 0.02
                Kd_teta = 0.001

                error = delta_deg
                self.error_theta_integral += error
                derivada = error - self.error_prev
                self.error_prev = error
                control_teta = Kp_teta*error + Ki_teta*self.error_theta_integral + Kd_teta*derivada
                

                # velocidad control
                
                kp_dist = 0.11
                ki_dist = 0.0015

                xb, yb = bola
                dx, dy = xb - xr, yb - yr
                distancia = math.sqrt((dx**2)+(dy**2))
                self.error_distancia_integral += distancia
                control_dist = kp_dist*distancia + ki_dist*self.error_distancia_integral

                # --- Convertir control a giro diferencial ---
                # control positivo → girar derecha (rueda izquierda avanza, derecha retrocede)
                vL = control_teta + control_dist
                vR = -control_teta + control_dist

                # Limitar a rango seguro
                vL = self._clamp(vL, -100, 100)
                vR = self._clamp(vR, -100, 100)

                comandos.append((robot_id, vL, vR))
                
        elif estado == "pausa":
            for i in range(len(aliados)):
                if aliados[i] is not None:
                    comandos.append((f"robot{i+1}", 0, 0))
                self.error_prev = 0
                self.error_theta_integral = 0
                self.error_distancia_integral = 0   
                self.estado_trayectoria = "p1"  

        return comandos

    def formatear_comando(self, comandos): # Dar formato admitido por los robots
        """
        Transforma la lista [(robot_id, vL, vR), ...] en un solo string.
        Omite robots None.
        """
        partes = []
        for cmd in comandos:
            if cmd is None:
                continue
            robot_id, vL, vR = cmd
            partes.append(f"{robot_id} = ({vL},{vR})")
        return ", ".join(partes)

    def enviar_comandos(self, comandos):
        mensaje = self.formatear_comando(comandos)
        for (sock, ip) in self.sockets:
            sock.sendto(mensaje.encode(), (ip, 5005))


# Clase para la interfaz
class Interfaz:
    def __init__(self):
        self.mouse_pos = (0,0)
        cv2.namedWindow("Juego")
        cv2.setMouseCallback("Juego", self._mouse_callback)

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            self.mouse_pos = (x, y)

    def mostrar(self, frame, aliados, rivales, bola, estado, angulos, mov=None):
        display = frame.copy()
        
        # Dibujar aliados con angulos y número de robot
        for i, pos in enumerate(aliados):
            if pos is None:
                continue
            x, y = pos
            cv2.circle(display, (x, y), 3, (255, 0, 0), -1)
                    # Calcular el ángulo de error y la dirección hacia la pelota
            delta_deg = mov.angulo_hacia_pelota(aliados, bola, angulos)

            # Mostrar texto: número de robot
            texto_robot = f"Robot{i+1}"
            cv2.putText(display, texto_robot, (x - 20, y - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            if i < len(angulos):
                texto_angulo = f"{int(delta_deg)}"
                cv2.putText(display, texto_angulo, (x + 15, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

                longitud_linea = 40
                rad = math.radians(angulos[i])
                x2 = int(x + longitud_linea * math.cos(rad))
                y2 = int(y + longitud_linea * math.sin(rad))
                cv2.line(display, (x, y), (x2, y2), (255, 255, 0), 2)

        # Dibujar bola
        if bola is not None:
            cv2.circle(display, (int(bola[0]), int(bola[1])), 3, (0, 255, 0), -1)

        # Mostrar estado
        cv2.putText(display, f"Estado: {estado}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        
        # Mostrar posicion del mouse
        h, w, _ = display.shape
        mouse_text = f"Mouse: {self.mouse_pos}"
        cv2.putText(display, mouse_text, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,255,200), 2)

    # Mostrar el ángulo de error
        cv2.putText(display, f"Error Angulo: {int(delta_deg)}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Dibujar el vector hacia la pelota
        for i, pos in enumerate(aliados):
            if pos is None or bola is None:
                continue
            x, y = pos
            xb, yb = bola
            cv2.arrowedLine(display, (x, y), (int(xb), int(yb)), (0, 255, 255), 2)

        cv2.imshow("Juego", display)


def obtener_cancha_pts(camera_index=1, frame_width=1280, frame_height=720, archivo="cancha_pts.npy"):

    if os.path.exists(archivo):
        return np.load(archivo)

    points = []
    temp_frame = None

    def click_event(event, x, y, flags, param):
        nonlocal temp_frame
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            cv2.circle(temp_frame, (x, y), 5, (0, 255, 255), -1)
            cv2.imshow("Selecciona cancha", temp_frame)
            if len(points) == 16:
                cv2.destroyWindow("Selecciona cancha")

    # Capturar un frame
    cap = cv2.VideoCapture(camera_index,cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
    ret, temp_frame = cap.read()
    cap.release()

    cancha_pts = None
    if ret:
        cv2.imshow("Selecciona cancha", temp_frame)
        cv2.setMouseCallback("Selecciona cancha", click_event)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        if len(points) == 16:
            display_h, display_w = temp_frame.shape[:2]
            scale_x = frame_width / display_w
            scale_y = frame_height / display_h
            points_scaled = [(int(x * scale_x), int(y * scale_y)) for (x, y) in points]
            cancha_pts = np.array(points_scaled, np.int32).reshape((-1, 1, 2))
            # Guardar en archivo .npy
            np.save(archivo, cancha_pts)

    return cancha_pts

def obtener_click_unico(window_name="Juego"):
    punto = []

    def callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            punto.append((x, y))
            cv2.setMouseCallback(window_name, lambda *args: None)

    cv2.setMouseCallback(window_name, callback)

    while len(punto) == 0:
        cv2.waitKey(1)

    return punto[0]

def pedir_dos_coordenadas(window_name="Juego"):
    print("Haz click para seleccionar el primer punto.")
    p1 = obtener_click_unico(window_name)
    print("Primer punto:", p1)

    print("Haz click para seleccionar el segundo punto.")
    p2 = obtener_click_unico(window_name)
    print("Segundo punto:", p2)

    return p1, p2

# Función principal del sistema
def bucle_principal():

    cancha_pts = obtener_cancha_pts(camera_index=1)
    if cancha_pts is None:
        return
    
    vision = Vision()
    vision.cancha_pts = cancha_pts
    mov = Movimiento(["192.168.3.7", "10.32.176.140", "10.34.145.98"])
    interfaz = Interfaz()

    estado = "pausa"  # Estado que depende de la lógica del partido
    pausado = False           # Control manual por teclado
    estado_especial = "jugando"
    estado_actual = "PAUSA"
    p1 = None
    p2 = None

    try:
        while True:
            vision.procesar_frame()
            frame = vision.ultimo_frame
            if frame is None:
                continue

            aliados = vision.aliados
            rivales = vision.rivales
            bola = vision.bola
            angulos = vision.angulos
            
            # Captura de tecla para ordenes especiales
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'): # s --> pausa
                pausado = not pausado  # toggle True/False

            if key == ord('c'):
                print("Modo selección de dos puntos activado.")
                p1, p2 = pedir_dos_coordenadas("Juego")
                print("Coordenadas elegidas:", p1, p2)

            if key == ord('e'):
                mov.exportar_a_excel("errores_angulares.xlsx")

            # ---- 3. Estado final considerando la pausa ----
            if pausado:
                estado = "pausa"
                estado_actual = "PAUSA"
                estado_especial = "jugando"
            else:
                estado = "jugando"
                estado_actual = "JUGANDO" 
                estado_especial = "jugando"

            comandos = mov.calcular_movimiento(aliados, rivales, bola, angulos, estado, estado_especial, p1, p2)
            msg = mov.formatear_comando(comandos)
            print(msg)

            interfaz.mostrar(frame, aliados, rivales, bola, estado_actual, angulos, mov)

            mov.enviar_comandos(comandos)

            time.sleep(0.05)  # control de velocidad del bucle

    finally:
        vision.liberar()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    bucle_principal()


