# Contiene las luces de los carteles: quita el resplandor que se desparrama y comprime las luces altas.
# Lee cuadros RGB24 1080x1920 por stdin y los escribe por stdout.
import sys, numpy as np, cv2
import os
W, H = int(os.environ.get('W', 1080)), int(os.environ.get('H', 1920))
ESC = W / 1080.0
K_GLOW = float(sys.argv[1]) if len(sys.argv) > 1 else 0.85
KNEE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.68
def proc(img):
    f = img.astype(np.float32) / 255.0
    Y = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    fuente = np.clip((Y - 0.72) / 0.22, 0, 1)
    # resplandor: luz de las fuentes desparramada (dos radios), calculado en chico para que sea rápido
    sm = cv2.resize(f * fuente[..., None], (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    g = 0.3 * cv2.GaussianBlur(sm, (0, 0), 9 * ESC) + 0.35 * cv2.GaussianBlur(sm, (0, 0), 30 * ESC) + 0.35 * cv2.GaussianBlur(sm, (0, 0), 75 * ESC)
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    lejos = (1 - fuente)[..., None]
    out = f - K_GLOW * g * lejos * 1.6
    out = np.maximum(out, f * 0.3)
    # luces altas comprimidas con rodilla suave, sin cambiar el color
    Y2 = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    over = np.maximum(Y2 - KNEE, 0)
    Yt = np.where(Y2 > KNEE, KNEE + (1 - KNEE) * (1 - np.exp(-over / (1 - KNEE) * 1.25)) / (1 - np.exp(-1.25)) * 0.92, Y2)
    out = out * ((Yt + 1e-4) / (Y2 + 1e-4))[..., None]
    # canales que se pasan de 1 en las pantallas saturadas: bajar el exceso hacia el color
    m = np.maximum(out.max(axis=2, keepdims=True), 1e-4)
    out = np.where(m > 0.97, out * (0.97 / m), out)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
n = W * H * 3
inp, outp = sys.stdin.buffer, sys.stdout.buffer
while True:
    b = inp.read(n)
    if len(b) < n: break
    outp.write(proc(np.frombuffer(b, np.uint8).reshape(H, W, 3)).tobytes())
