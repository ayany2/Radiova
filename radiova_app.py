import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image

from merge_dental_models import (
    load_models,
    run_segmentation,
    run_detection,
    merge_case,
    draw_case,
    generate_report,
    generate_ai_report,
)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

PANEL_COLOR = "#1E1E1E"
BG_COLOR = "#141414"
PILL_FILLED = "#D9EAFB"
PILL_TEXT_DARK = "#111111"

LANG_LABELS = {"English": "en", "العربية": "ar", "Français": "fr"}


class RadiovaApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Radiova")
        self.geometry("1000x650")
        self.configure(fg_color=BG_COLOR)
        self.seg_model = None
        self.det_model = None
        self.current_image_path = None
        self.report_text = ""
        self.overlay_pil_image = None
        self._build_top_bar()
        self._build_panels()
        self._build_bottom_bar()
        self.status_label.configure(text="Loading models...")
        threading.Thread(target=self._load_models_bg, daemon=True).start()

#UI

    def _build_top_bar(self):
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=24, pady=(20, 10))
        LOGO_MAX_SIZE = (300, 80)
        try:
            logo_pil = Image.open("assets/logo.png")
            orig_w, orig_h = logo_pil.size
            scale = min(LOGO_MAX_SIZE[0] / orig_w, LOGO_MAX_SIZE[1] / orig_h)
            new_size = (int(orig_w * scale), int(orig_h * scale))
            logo_pil = logo_pil.resize(new_size, Image.LANCZOS)
            self.logo_image = ctk.CTkImage(logo_pil, size=logo_pil.size)
            ctk.CTkLabel(top, image=self.logo_image, text="").pack(side="left")
        except FileNotFoundError:
            ctk.CTkLabel(top, text="RADIOVA", font=("Arial", 18, "bold")).pack(side="left")
        ctk.CTkButton(
            top, text="Log In", width=90, corner_radius=20,
            fg_color=PILL_FILLED, text_color=PILL_TEXT_DARK, hover_color="#BFDFFB",
        ).pack(side="right", padx=(8, 0))
        ctk.CTkButton(
            top, text="Sign In", width=90, corner_radius=20,
            fg_color="transparent", border_width=1, border_color="#555",
        ).pack(side="right", padx=(8, 0))
        self.lang_menu = ctk.CTkOptionMenu(
            top, values=list(LANG_LABELS.keys()),
            fg_color=PILL_FILLED, button_color=PILL_FILLED, button_hover_color="#BFDFFB",
            text_color=PILL_TEXT_DARK, dropdown_fg_color=PANEL_COLOR, dropdown_text_color="#EDEDED",
            corner_radius=20, width=110,
        )
        self.lang_menu.set("English")
        self.lang_menu.pack(side="right", padx=(8, 0))
        self.status_label = ctk.CTkLabel(top, text="", text_color="#888")
        self.status_label.pack(side="right", padx=(0, 16))
    def _build_panels(self):
        mid = ctk.CTkFrame(self, fg_color="transparent")
        mid.pack(fill="both", expand=True, padx=24, pady=10)
        mid.grid_columnconfigure(0, weight=1)
        mid.grid_columnconfigure(1, weight=1)
        mid.grid_rowconfigure(0, weight=1)
        self.upload_panel = ctk.CTkFrame(mid, fg_color=PANEL_COLOR, corner_radius=16)
        self.upload_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.upload_button = ctk.CTkButton(
            self.upload_panel, text="Upload an Image", corner_radius=20,
            fg_color=PILL_FILLED, text_color=PILL_TEXT_DARK, hover_color="#BFDFFB",
            command=self.on_upload_click,
        )
        self.upload_button.place(relx=0.5, rely=0.5, anchor="center")
        self.image_label = ctk.CTkLabel(self.upload_panel, text="")  
        self.resume_panel = ctk.CTkFrame(mid, fg_color=PANEL_COLOR, corner_radius=16)
        self.resume_panel.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        ctk.CTkLabel(
            self.resume_panel, text="Resume", font=("Arial", 15, "bold"), anchor="w",
        ).pack(fill="x", padx=16, pady=(16, 8))
        self.resume_textbox = ctk.CTkTextbox(self.resume_panel, wrap="word", fg_color=PANEL_COLOR)
        self.resume_textbox.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self.resume_textbox.configure(state="disabled")
    def _build_bottom_bar(self):
        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.pack(pady=(10, 24))
        ctk.CTkButton(
            bottom, text="print", width=90, corner_radius=20,
            fg_color="transparent", border_width=1, border_color="#555",
            command=self.on_print_click,
        ).pack(side="left", padx=6)
        ctk.CTkButton(
            bottom, text="save", width=90, corner_radius=20,
            fg_color=PILL_FILLED, text_color=PILL_TEXT_DARK, hover_color="#BFDFFB",
            command=self.on_save_click,
        ).pack(side="left", padx=6)

# fin UI

    def _load_models_bg(self):
        try:
            self.seg_model, self.det_model = load_models()
            self.status_label.configure(text="Ready")
        except Exception as e:
            self.status_label.configure(text="Model load failed")
            messagebox.showerror("Error", f"Could not load models:\n{e}")
    def on_upload_click(self):
        if self.seg_model is None or self.det_model is None:
            messagebox.showinfo("Please wait", "Models are still loading, try again in a moment.")
            return
        path = filedialog.askopenfilename(
            title="Select an X-ray image",
            filetypes=[("Images", "*.png *.jpg *.jpeg")],
        )
        if not path:
            return
        self.current_image_path = path
        self.status_label.configure(text="Analyzing...")
        self.upload_button.configure(state="disabled")
        threading.Thread(target=self._analyze_bg, args=(path,), daemon=True).start()
    def _analyze_bg(self, path):
        try:
            teeth = run_segmentation(self.seg_model, path)
            findings = run_detection(self.det_model, path)
            teeth, unassigned = merge_case(teeth, findings)
            overlay_path = os.path.join(os.path.dirname(path), "_radiova_overlay.png")
            draw_case(path, teeth, unassigned, out_path=overlay_path)
            lang_code = LANG_LABELS[self.lang_menu.get()]
            report = generate_report(teeth, unassigned, lang=lang_code)
            self._on_analysis_done(overlay_path, report)
        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Error", f"Analysis failed:\n{e}"))
            self.after(0, lambda: self.status_label.configure(text="Error"))
        finally:
            self.after(0, lambda: self.upload_button.configure(state="normal"))
    def _on_analysis_done(self, overlay_path, report_text):
        def update():
            pil_img = Image.open(overlay_path)
            pil_img.thumbnail((480, 480))
            self.overlay_pil_image = ctk.CTkImage(pil_img, size=pil_img.size)
            self.upload_button.place_forget()
            self.image_label.configure(image=self.overlay_pil_image, text="")
            self.image_label.place(relx=0.5, rely=0.5, anchor="center")
            self.report_text = report_text
            self.resume_textbox.configure(state="normal")
            self.resume_textbox.delete("1.0", "end")
            self.resume_textbox.insert("1.0", report_text)
            self.resume_textbox.configure(state="disabled")
            self.status_label.configure(text="Ready")
        self.after(0, update)
    def on_save_click(self):
        if not self.report_text:
            messagebox.showinfo("Nothing to save", "Analyze an image first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text file", "*.txt")],
            initialfile="resume.txt",
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.report_text)
            messagebox.showinfo("Saved", "Resume saved.")
    def on_print_click(self):
        messagebox.showinfo("Print", "Print isn't wired up yet")
if __name__ == "__main__":
    app = RadiovaApp()
    app.mainloop()