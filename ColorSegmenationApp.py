import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
import cv2
import ttkbootstrap as tb
from traitement import traiter_image

class ColorSegmentationApp:
    def __init__(self):
        self.root = tb.Window(themename="superhero")
        self.root.title("Segmentation Couleur")
        self.root.geometry("900x600")
        self.root.resizable(False, False)

        # --- Style ttkbootstrap ---
        style = tb.Style(theme="superhero")  # Thème moderne

        # --- Variables ---
        self.filepath = tk.StringVar()
        self.lower_hsv = [tk.IntVar(), tk.IntVar(), tk.IntVar()]
        self.upper_hsv = [tk.IntVar(), tk.IntVar(), tk.IntVar()]
        self.lower_lab = [tk.IntVar(), tk.IntVar(), tk.IntVar()]
        self.upper_lab = [tk.IntVar(), tk.IntVar(), tk.IntVar()]

        # --- Frames ---
        frame_top = tb.Frame(self.root)
        frame_top.pack(pady=10, fill="x")

        frame_sliders = tb.Labelframe(self.root, text="Paramètres HSV / LAB", padding=10)
        frame_sliders.pack(pady=10, fill="x")

        frame_buttons = tb.Frame(self.root)
        frame_buttons.pack(pady=10)

        # --- Choix image ---
        tb.Label(frame_top, text="Image :").pack(side="left", padx=5)
        self.entry_image = tb.Entry(frame_top, textvariable=self.filepath, width=50)
        self.entry_image.pack(side="left", padx=5)
        tb.Button(frame_top, text="Parcourir", command=self.choisir_image).pack(side="left", padx=5)

        tb.Button(frame_top, text="Choisir couleur", command=self.choisir_couleur_image).pack(side="left", padx=5)

        # --- Sliders HSV ---
        for i, channel in enumerate(["H", "S", "V"]):
            tb.Label(frame_sliders, text=f"Lower {channel}").grid(row=0, column=i*2, padx=5, pady=5)
            tb.Scale(frame_sliders, from_=0, to=179 if channel=="H" else 255,
                    variable=self.lower_hsv[i], orient="horizontal", length=150).grid(row=0, column=i*2+1)
            tb.Label(frame_sliders, text=f"Upper {channel}").grid(row=1, column=i*2, padx=5, pady=5)
            tb.Scale(frame_sliders, from_=0, to=179 if channel=="H" else 255,
                    variable=self.upper_hsv[i], orient="horizontal", length=150).grid(row=1, column=i*2+1)

        # --- Sliders LAB ---
        for i, channel in enumerate(["L", "A", "B"]):
            tb.Label(frame_sliders, text=f"Lower {channel}").grid(row=2, column=i*2, padx=5, pady=5)
            tb.Scale(frame_sliders, from_=0, to=255,
                    variable=self.lower_lab[i], orient="horizontal", length=150).grid(row=2, column=i*2+1)
            tb.Label(frame_sliders, text=f"Upper {channel}").grid(row=3, column=i*2, padx=5, pady=5)
            tb.Scale(frame_sliders, from_=0, to=255,
                    variable=self.upper_lab[i], orient="horizontal", length=150).grid(row=3, column=i*2+1)

        # --- Bouton segmenter ---
        tb.Button(frame_buttons, text="Segmenter", bootstyle="success", command=self.lancer_traitement).pack(pady=10)

        # --- Canvas pour aperçu ---
        self.canvas = tk.Canvas(self.root, width=400, height=300, bg="black")
        self.canvas.pack(pady=10)
        self.img_tk = None

        self.root.mainloop()

    # --- Fonctions ---
    def choisir_image(self):
        filepath = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.png *.jpeg")])
        if filepath:
            self.filepath.set(filepath)
            # Afficher aperçu
            img = Image.open(filepath)
            img.thumbnail((400,300))
            self.img_tk = ImageTk.PhotoImage(img)
            self.canvas.create_image(200,150, image=self.img_tk)

    def choisir_couleur_image(self):
        filepath = self.filepath.get()
        if not filepath:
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
                pixel = np.uint8([[[b, g, r]]])
                hsv = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0][0]
                lab = cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0][0]

                h_tol, s_tol, v_tol = 10, 40, 40
                l_tol, a_tol, b_tol = 20, 15, 15

                lower_hsv = np.clip(hsv - [h_tol,s_tol,v_tol], [0,0,0], [179,255,255])
                upper_hsv = np.clip(hsv + [h_tol,s_tol,v_tol], [0,0,0], [179,255,255])
                lower_lab = np.clip(lab - [l_tol,a_tol,b_tol], 0, 255)
                upper_lab = np.clip(lab + [l_tol,a_tol,b_tol], 0, 255)

                for i in range(3):
                    self.lower_hsv[i].set(lower_hsv[i])
                    self.upper_hsv[i].set(upper_hsv[i])
                    self.lower_lab[i].set(lower_lab[i])
                    self.upper_lab[i].set(upper_lab[i])

                cv2.destroyAllWindows()
                messagebox.showinfo("OK", "Couleur détectée → plages auto remplies.")

        cv2.imshow("Cliquez sur la couleur", clone)
        cv2.setMouseCallback("Cliquez sur la couleur", onclick)
        cv2.waitKey(0)

    def lancer_traitement(self):
        try:
            filepath = self.filepath.get()
            lower_hsv = np.array([var.get() for var in self.lower_hsv])
            upper_hsv = np.array([var.get() for var in self.upper_hsv])
            lower_lab = np.array([var.get() for var in self.lower_lab])
            upper_lab = np.array([var.get() for var in self.upper_lab])

            img_rgb, hsv, lab, mask_hsv, result_hsv, mask_lab, result_lab = traiter_image(
                filepath, lower_hsv, upper_hsv, lower_lab, upper_lab
            )

            # Affichage matplotlib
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

        

# --- Lancement ---

app = ColorSegmentationApp()

