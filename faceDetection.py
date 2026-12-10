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

def start_videoRPocessing(self):
    try:
        source=int(self.video_source.get())
    except ValueError:
        source=self.video.source.get()

    self.video_capture=cv2.videoCapture(source)
    if not self.video_capture.isOpened():
        messagebox.showerror("Error","could not open video source")
        return
    self.is_processing_video=True
    self.start_video_button.confing(stake=tk.DISABLED)
    self.stop_video_button.config(stake=tk.NORMAL)

    threading.Thread(target=self.process_video,daemon=True).start()

# when the user clicks the Stop button, this function stops the camera from running
def stop_video_processing(self):
    # Tell the application to stop processing video
    self.is_processing_video = False
    # Check if the camera is open
    if self.video_capture:
        # Release the camera
        self.video_capture.release()
    # Enable the Start Video button
    self.start_video_button.config(state=tk.NORMAL)
    self.stop_video_button.config(state=tk.DISABLED)

def process_video(self):

    # Keep processing video while video processing is True
    while self.is_processing_video:
        # Try to read a picture from the webcam
        try:
            # ret tells us if a picture was received
            # frame contains the actual picture from the webcam
            ret, frame = self.video_capture.read()
        # If an error happens while reading the camera, stop the loop
        except:
            break
        # Check if the webcam failed to give us a picture
        if not ret:
            # Stop the loop if no picture was received
            break
        # Convert the colour picture (BGR) into a grayscale picture
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Search the grayscale picture for faces
        faces = self.cascade.detectMultiScale(
            # The grayscale picture that Haar Cascade will examine
            gray,
            # Control how the picture size changes during searching
            scaleFactor=self.scale_factor.get(),
            # Control how many nearby detections must agree
            minNeighbors=self.min_neighbors.get(),
            # Set the smallest face size to search for
            minSize=(self.min_size.get(), self.min_size.get())
        )
        # Go through every face found by Haar Cascade
        # x = left position, y = top position
        # w = face width, h = face height
        for (x, y, w, h) in faces:
            # Draw a rectangle around the detected face
            # (x, y) = starting point
            # (x+w, y+h) = ending point
            # (250, 0, 0) = rectangle colour in BGR
            # 2 = rectangle thickness
            cv2.rectangle(frame, (x, y), (x+w, y+h), (250, 0, 0), 2)
        # Display the picture with rectangles in the Tkinter application
        self.show_video_frame(frame)
    # Clear the displayed picture when video processing stops
    self.video_label.configure(image=None)  

def show_video_frame(self, frame):
    # Convert the image from OpenCV's BGR format to RGB format
    cv_img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Convert the image into Pillow format
    #Pillow helps to edit to resize in general to work with the image
    img_pil = Image.fromarray(cv_img_rgb)
    # Convert the Pillow image into a format Tkinter can display
    img_tk = ImageTk.PhotoImage(image=img_pil)
    # Keep a reference to the image so Python does not remove it
    self.video_label.imgtk = img_tk
    # Display the image inside the video label
    self.video_label.configure(image=img_tk)

def save_settings(self):
    # Create a dictionary to store the face detection settings
    settings = {
        # Get the current Scale Factor value
        "scale_factor": self.scale_factor.get(),
        # Get the current Min Neighbors value
        "min_neighbors": self.min_neighbors.get(),
        # Get the current Min Size value
        "min_size": self.min_size.get()
    }
    # Open a JSON file where we will save the settings
    # "w" means write or save information
    with open("face_detection_settings.json", "w") as f:
        # Save the dictionary information into the JSON file
        json.dump(settings, f, indent=4)
    # Show a message telling the user that settings were saved
    messagebox.showinfo("Success", "Settings saved successfully!")

def load_settings(self):
    # Try to open and read the saved settings
    try:
        # Open the JSON file in read mode
        # "r" means read information
        with open("face_detection_settings.json", "r") as f:
            # Read the saved JSON information
            # Convert it into a Python dictionary
            settings = json.load(f)
        # Get the saved Scale Factor
        # If it does not exist, use 1.1
        self.scale_factor.set(settings.get("scale_factor", 1.1))
        # Get the saved Min Neighbors
        # If it does not exist, use 5
        self.min_neighbors.set(settings.get("min_neighbors", 5))
        # Get the saved Min Size
        # If it does not exist, use 30
        self.min_size.set(settings.get("min_size", 30))
    # If the JSON file does not exist, handle the error
    except FileNotFoundError:

        # Do nothing and continue using the default settings
        pass

def main():
    # Create the main Tkinter application window
    root = tk.Tk()
    # Create an object from our FaceDetectionApp class
    # Pass the main window to the application
    app = FaceDetectionApp(root)
    # Keep the application running
    # Wait for the user to click buttons or interact with the window
    root.mainloop()

# Check if this Python file is being run directly
if __name__ == "__main__":

    # Call the main function to start the application
    main()


        











