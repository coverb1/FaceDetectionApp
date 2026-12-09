import cv2 as cv
# e are importing a tool that helps us create the application window.
import tkinter as tk
# filedialog: Allows users to select files from their computer.
# messagebox: Shows small messages or warning windows.
from tkinter import filedialog,messagebox,ttk
# - Image helps us open, edit, and resize images.
# - ImageTk helps us display images inside a Tkinter window.
from PIL import image, imageTK
import numpy as np
# json is used to store and read data in JSON format.
import json 
# threading helps a program perform different tasks without stopping everything else
import threading

class FaceDetectionApp:

    def __init__(self, root):

        self.root = root
        self.root.title("Advanced FaceDetection App")
        self.root.geometry("800x900")

        # Create style
        self.style = ttk.Style()
        self.style.theme_use("clam")

        # Initialize variables
        self.image = None
        self.video_capture = None
        self.is_processing_video = False

        # Load face detection model
        self.cascade = cv.CascadeClassifier(
            cv.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        # Create Notebook
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True)

        # Create Frames
        self.image_tab = ttk.Frame(self.notebook)
        self.video_tab = ttk.Frame(self.notebook)
        self.settings_tab = ttk.Frame(self.notebook)

        # Add tabs
        self.notebook.add(self.image_tab, text="Image Processing")
        self.notebook.add(self.video_tab, text="Video Processing")
        self.notebook.add(self.settings_tab, text="Settings")

        # Setup interfaces
        self.setup_image_tab()
        self.setup_video_tab()
        self.setup_settings_tab()

        # Load settings
        self.load_settings()

    
def setup_image_tab(self):
    # Create upload image button
    self.upload = ttk.Button(
        self.image_tab,
        text="Upload Image",
        command=self.upload_image
    )
    self.upload.pack(pady=10)

    # Create detect faces button
    self.detect_button = ttk.Button(
        self.image_tab,
        text="Detect Faces",
        command=self.detect_faces,
        state=tk.DISABLED
    )
    self.detect_button.pack(pady=10)

    # Create image display area
    self.display_label = ttk.Label(self.image_tab)
    self.display_label.pack(expand=True)



def setup_video_tab(self):
    self.video_souce=tk.StringVar(value="0")
    self.video_source_entry=ttk.Entry(self.video_tab,textvariable=self.video.source)
    self.video_source_entry.pack(pady=10)

    self.start_video_button=ttk.Button(self.video_tab,text="Start video processing",command=self.start_video_processing)
    self.start_video_button.pack(pady=10)
    self.stop_video_button=ttk.Button(self.video_tab, text="stop Video Processing",
                                      command=self.stop_video_processing, stake=tk.DISABLED)
    self.stop_video_button.pack(pady=10)

    self.video_label=ttk.Label(self.video_tab)
    self.video_label.pack(expand=True)

def setup_settings_tab(self):
    self.scale_factor=tk.DoubleVar(value=1)
    self.min_neighbors=tk.IntVar(value=5)
    self.min_size=tk.IntVar(value=30)

    ttk.Label(self.settings_tab, text="scaleFactor:").grid(row=0,column=0,padx=5,pady=5)
    ttk.Entry(self.settings_tab, textvariable=self.min_neighbors).grid(row=0,column=1,padx=5,pady=5)

    ttk.Label(self.settings_tab, text="Min Neighbors:").grid(row=1,column=0,padx=5,pady=5)
    ttk.Entry(self.settings_tab, textvariable=self.scale_factor).grid(row=1,column=1,padx=5,pady=5)

    ttk.Label(self.settings_tab, text="Min Size:").grid(row=2,column=0,padx=5,pady=5)
    ttk.Entry(self.settings_tab, textvariable=self.min_size).grid(row=2,column=1,padx=5,pady=5)

    ttk.Button(self.settings_tab, text="save settings", command=self.save.settings).grid(row=3,column=0,columnspan=2,padx=5,pady=5)

def uploadImages(self):

    # Open a window to select an image
    filePath = filedialog.askopenfilename(
        filetypes=[("Images Files", "*.jpg *.png *.jpeg")])
    # Check if the user selected an image
    if filePath:
        # Read the selected image using OpenCV
        self.image = cv2.imread(filePath)
        # Display the image
        self.show_image(self.image)
        # Enable the Detect button
        self.detect_button.config(state=tk.NORMAL)

def detect_faces(self):
    if self.image is None:
        messagebox.showwarning("Warning", "Please upload image first")
        return
    # Convert image to grayscale
    gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
    # Detect faces
    faces = self.cascade.detectMultiScale(
        gray,
        scaleFactor=self.scale_factor.get(),
        minNeighbors=self.min_neighbors.get(),
        minSize=(self.min_size.get(), self.min_size.get())
    )
    # Draw rectangles around detected faces
    for (x, y, w, h) in faces:
        cv2.rectangle( self.image,(x, y),(x + w, y + h),(250, 0, 0),2)

    # Display the image
    self.show_image(self.image)

    # Enable Save button
    self.save_button.config(state=tk.NORMAL)

def showImage(self, cv_img):

    # Convert BGR to RGB
    cv_img_rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)

    # Convert image to Pillow format
    img_pil = Image.fromarray(cv_img_rgb)

    # Convert Pillow image to Tkinter format
    img_tk = ImageTk.PhotoImage(image=img_pil)

    # Keep a reference to the image
    self.display_label.imgtk = img_tk

    # Display the image
    self.display_label.configure(image=img_tk)

def save_image(self):
    if self.images is None:
        messagebox.showwarning("Warning","No processed image to save!")
        return
    file_path=filedialog.asksaveasfilename(defaultextension=".jpg",filetypes=[("jpeg files","*jpg")])
    if file_path:
        cv2.imwrite(file_path,self.image)
        messagebox.showinfo("success , image saved sucessful!")











