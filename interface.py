import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import matplotlib.pyplot as plt
from traitement import traiter_image
import cv2
def choisir_image():
    filepath = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.png *.jpeg")])
    if filepath:
        entry_image.delete(0, tk.END)
        entry_image.insert(0, filepath)

def choisir_couleur_image():
    filepath = entry_image.get()
    if filepath == "":
        messagebox.showerror("Erreur", "Choisissez une image d'abord.")
        return

    img = cv2.imread(filepath)
    if img is None:
        messagebox.showerror("Erreur", "Impossible de lire l'image.")
        return

    clone = img.copy()

    def onclick(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            b, g, r = clone[y, x]

            pixel = np.uint8([[ [b, g, r] ]])

            hsv = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0][0]
            lab = cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0][0]

            # Tolerances
            h_tol, s_tol, v_tol = 10, 40, 40
            l_tol, a_tol, b_tol = 20, 15, 15

            lower_hsv = np.clip(hsv - [h_tol, s_tol, v_tol], [0,0,0], [179,255,255])
            upper_hsv = np.clip(hsv + [h_tol, s_tol, v_tol], [0,0,0], [179,255,255])

            lower_lab = np.clip(lab - [l_tol, a_tol, b_tol], 0, 255)
            upper_lab = np.clip(lab + [l_tol, a_tol, b_tol], 0, 255)

            # Fill entries automatically
            entry_lower_h.delete(0, tk.END); entry_lower_h.insert(0, lower_hsv[0])
            entry_lower_s.delete(0, tk.END); entry_lower_s.insert(0, lower_hsv[1])
            entry_lower_v.delete(0, tk.END); entry_lower_v.insert(0, lower_hsv[2])

            entry_upper_h.delete(0, tk.END); entry_upper_h.insert(0, upper_hsv[0])
            entry_upper_s.delete(0, tk.END); entry_upper_s.insert(0, upper_hsv[1])
            entry_upper_v.delete(0, tk.END); entry_upper_v.insert(0, upper_hsv[2])

            entry_lower_l.delete(0, tk.END); entry_lower_l.insert(0, lower_lab[0])
            entry_lower_a.delete(0, tk.END); entry_lower_a.insert(0, lower_lab[1])
            entry_lower_b.delete(0, tk.END); entry_lower_b.insert(0, lower_lab[2])

            entry_upper_l.delete(0, tk.END); entry_upper_l.insert(0, upper_lab[0])
            entry_upper_a.delete(0, tk.END); entry_upper_a.insert(0, upper_lab[1])
            entry_upper_b.delete(0, tk.END); entry_upper_b.insert(0, upper_lab[2])

            cv2.destroyAllWindows()
            messagebox.showinfo("OK", "Couleur détectée → plages auto remplies.")

    cv2.imshow("Cliquez sur la couleur", clone)
    cv2.setMouseCallback("Cliquez sur la couleur", onclick)
    cv2.waitKey(0)

def lancer_traitement():
    try:
        filepath = entry_image.get()
        # Lire valeurs HSV
        lower_h = int(entry_lower_h.get())
        lower_s = int(entry_lower_s.get())
        lower_v = int(entry_lower_v.get())
        upper_h = int(entry_upper_h.get())
        upper_s = int(entry_upper_s.get())
        upper_v = int(entry_upper_v.get())
        lower_hsv = np.array([lower_h, lower_s, lower_v])
        upper_hsv = np.array([upper_h, upper_s, upper_v])

        # Lire valeurs LAB
        lower_l = int(entry_lower_l.get())
        lower_a = int(entry_lower_a.get())
        lower_b = int(entry_lower_b.get())
        upper_l = int(entry_upper_l.get())
        upper_a = int(entry_upper_a.get())
        upper_b = int(entry_upper_b.get())
        lower_lab = np.array([lower_l, lower_a, lower_b])
        upper_lab = np.array([upper_l, upper_a, upper_b])

        img_rgb, hsv, lab, mask_hsv, result_hsv, mask_lab, result_lab = traiter_image(
            filepath, lower_hsv, upper_hsv, lower_lab, upper_lab
        )

        # Affichage
        plt.figure(figsize=(12,8))
        plt.subplot(2,3,1)
        plt.title("Image RGB")
        plt.imshow(img_rgb)
        plt.axis("off")

        plt.subplot(2,3,2)
        plt.title("Image HSV (teinte H visualisée en RGB)")
        hsv_display = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        plt.imshow(hsv_display)
        plt.axis("off")

        plt.subplot(2,3,3)
        plt.title("Image LAB (visualisée en RGB)")
        lab_display = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        plt.imshow(lab_display)
        plt.axis("off")

        plt.subplot(2,3,4)
        plt.title("Masque HSV")
        plt.imshow(mask_hsv, cmap="gray")
        plt.axis("off")

        plt.subplot(2,3,5)
        plt.title("Résultat HSV")
        plt.imshow(result_hsv)
        plt.axis("off")

        plt.subplot(2,3,6)
        plt.title("Résultat LAB")
        plt.imshow(result_lab)
        plt.axis("off")

        plt.tight_layout()
        plt.show()

    except Exception as e:
        messagebox.showerror("Erreur", str(e))

# --- Interface Tkinter ---
root = tk.Tk()
root.title("Segmentation Couleur")

tk.Label(root, text="Image:").grid(row=0, column=0)
entry_image = tk.Entry(root, width=50)
entry_image.grid(row=0, column=1)
tk.Button(root, text="Parcourir", command=choisir_image).grid(row=0, column=2)
tk.Button(root, text="Choisir Couleur", command=choisir_couleur_image).grid(row=1, column=1)

# HSV
tk.Label(root, text="Lower HSV H,S,V").grid(row=2, column=0)
entry_lower_h = tk.Entry(root, width=5); entry_lower_h.grid(row=2, column=1, sticky="W")
entry_lower_s = tk.Entry(root, width=5); entry_lower_s.grid(row=2, column=1)
entry_lower_v = tk.Entry(root, width=5); entry_lower_v.grid(row=2, column=1, sticky="E")

tk.Label(root, text="Upper HSV H,S,V").grid(row=3, column=0)
entry_upper_h = tk.Entry(root, width=5); entry_upper_h.grid(row=3, column=1, sticky="W")
entry_upper_s = tk.Entry(root, width=5); entry_upper_s.grid(row=3, column=1)
entry_upper_v = tk.Entry(root, width=5); entry_upper_v.grid(row=3, column=1, sticky="E")

# LAB
tk.Label(root, text="Lower LAB L,A,B").grid(row=4, column=0)
entry_lower_l = tk.Entry(root, width=5); entry_lower_l.grid(row=4, column=1, sticky="W")
entry_lower_a = tk.Entry(root, width=5); entry_lower_a.grid(row=4, column=1)
entry_lower_b = tk.Entry(root, width=5); entry_lower_b.grid(row=4, column=1, sticky="E")

tk.Label(root, text="Upper LAB L,A,B").grid(row=5, column=0)
entry_upper_l = tk.Entry(root, width=5); entry_upper_l.grid(row=5, column=1, sticky="W")
entry_upper_a = tk.Entry(root, width=5); entry_upper_a.grid(row=5, column=1)
entry_upper_b = tk.Entry(root, width=5); entry_upper_b.grid(row=5, column=1, sticky="E")

tk.Button(root, text="Segmenter", command=lancer_traitement).grid(row=6, column=1)

root.mainloop()
