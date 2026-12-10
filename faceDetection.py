
# OpenCV helps us read, process and detect faces in images and videos.
import cv2 as cv

# Tkinter helps us create the application window.
import tkinter as tk

# Import file dialogs, message boxes and themed widgets.
from tkinter import filedialog, messagebox, ttk

# Pillow helps us prepare images for display in Tkinter.
from PIL import Image, ImageTk

# JSON helps us save and load settings.
import json


class FaceDetectionApp:

    def __init__(self, root):

        # Store the main application window.
        self.root = root

        # Set the window title and size.
        self.root.title("Advanced Face Detection App")
        self.root.geometry("900x750")

        # Set the application style.
        self.style = ttk.Style()
        self.style.theme_use("clam")

        # Store the uploaded image.
        self.image = None

        # Store the image after face detection.
        self.processed_image = None

        # Store the video camera.
        self.video_capture = None

        # Track whether video processing is running.
        self.is_processing_video = False

        # Create the settings variables.
        self.scale_factor = tk.DoubleVar(value=1.1)
        self.min_neighbors = tk.IntVar(value=5)
        self.min_size = tk.IntVar(value=30)

        # Create the video source variable.
        # 0 normally means the computer's default webcam.
        self.video_source = tk.StringVar(value="0")

        # Load the Haar Cascade face detection model.
        self.cascade = cv.CascadeClassifier(
            cv.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        # Check whether the Haar Cascade model loaded correctly.
        if self.cascade.empty():
            messagebox.showerror(
                "Error",
                "Could not load the Haar Cascade model."
            )
            self.root.destroy()
            return

        # Create the notebook that holds the three tabs.
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True)

        # Create the three tabs.
        self.image_tab = ttk.Frame(self.notebook)
        self.video_tab = ttk.Frame(self.notebook)
        self.settings_tab = ttk.Frame(self.notebook)

        # Add the tabs to the notebook.
        self.notebook.add(self.image_tab, text="Image Processing")
        self.notebook.add(self.video_tab, text="Video Processing")
        self.notebook.add(self.settings_tab, text="Settings")

        # Create the interface for each tab.
        self.setup_image_tab()
        self.setup_video_tab()
        self.setup_settings_tab()

        # Load previously saved settings.
        self.load_settings()

        # Stop the webcam when the user closes the window.
        self.root.protocol("WM_DELETE_WINDOW", self.close_app)

    # --------------------------------------------------
    # IMAGE PROCESSING TAB
    # --------------------------------------------------

    def setup_image_tab(self):

        # Create the Upload Image button.
        self.upload_button = ttk.Button(
            self.image_tab,
            text="Upload Image",
            command=self.upload_image
        )
        self.upload_button.pack(pady=10)

        # Create the Detect Faces button.
        self.detect_button = ttk.Button(
            self.image_tab,
            text="Detect Faces",
            command=self.detect_faces,
            state=tk.DISABLED
        )
        self.detect_button.pack(pady=10)

        # Create the Save Image button.
        self.save_button = ttk.Button(
            self.image_tab,
            text="Save Image",
            command=self.save_image,
            state=tk.DISABLED
        )
        self.save_button.pack(pady=10)

        # Create the area where the image will appear.
        self.display_label = ttk.Label(self.image_tab)
        self.display_label.pack(expand=True, pady=10)

    # --------------------------------------------------
    # UPLOAD IMAGE
    # --------------------------------------------------

    def upload_image(self):

        # Open a file selection window.
        file_path = filedialog.askopenfilename(
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp")
            ]
        )

        # Continue only if the user selected a file.
        if file_path:

            # Read the selected image using OpenCV.
            self.image = cv.imread(file_path)

            # Check whether OpenCV successfully read the image.
            if self.image is None:
                messagebox.showerror(
                    "Error",
                    "Could not open the selected image."
                )
                return

            # Make a separate copy for processing.
            self.processed_image = self.image.copy()

            # Display the uploaded image.
            self.show_image(self.image)

            # Enable the Detect Faces button.
            self.detect_button.config(state=tk.NORMAL)

            # Disable Save until an image has been processed.
            self.save_button.config(state=tk.DISABLED)

    # --------------------------------------------------
    # DETECT FACES IN AN IMAGE
    # --------------------------------------------------

    def detect_faces(self):

        # Check whether an image has been uploaded.
        if self.image is None:
            messagebox.showwarning(
                "Warning",
                "Please upload an image first."
            )
            return

        # Create a fresh copy so rectangles are not repeatedly drawn.
        self.processed_image = self.image.copy()

        # Convert the image from colour to grayscale.
        gray = cv.cvtColor(
            self.processed_image,
            cv.COLOR_BGR2GRAY
        )

        # Detect faces in the grayscale image.
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor.get(),
            minNeighbors=self.min_neighbors.get(),
            minSize=(
                self.min_size.get(),
                self.min_size.get()
            )
        )

        # Draw a rectangle around every detected face.
        for (x, y, w, h) in faces:

            # Draw the rectangle on the processed image.
            cv.rectangle(
                self.processed_image,
                (x, y),
                (x + w, y + h),
                (250, 0, 0),
                2
            )

        # Display the image with the rectangles.
        self.show_image(self.processed_image)

        # Enable the Save Image button.
        self.save_button.config(state=tk.NORMAL)

        # Tell the user how many faces were found.
        messagebox.showinfo(
            "Detection Complete",
            f"Faces detected: {len(faces)}"
        )

    # --------------------------------------------------
    # DISPLAY AN IMAGE IN TKINTER
    # --------------------------------------------------

    def show_image(self, cv_img):

        # Convert OpenCV's BGR image into RGB.
        cv_img_rgb = cv.cvtColor(
            cv_img,
            cv.COLOR_BGR2RGB
        )

        # Convert the NumPy image array into a Pillow image.
        img_pil = Image.fromarray(cv_img_rgb)

        # Convert the Pillow image into a Tkinter-compatible image.
        img_tk = ImageTk.PhotoImage(image=img_pil)

        # Keep a reference so Python does not remove the image.
        self.display_label.imgtk = img_tk

        # Display the image inside the label.
        self.display_label.configure(image=img_tk)

    # --------------------------------------------------
    # SAVE PROCESSED IMAGE
    # --------------------------------------------------

    def save_image(self):

        # Check whether there is an image to save.
        if self.processed_image is None:
            messagebox.showwarning(
                "Warning",
                "No processed image to save."
            )
            return

        # Open the Save As window.
        file_path = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[
                ("JPEG Files", "*.jpg"),
                ("PNG Files", "*.png")
            ]
        )

        # Continue if the user selected a save location.
        if file_path:

            # Save the processed image.
            success = cv.imwrite(
                file_path,
                self.processed_image
            )

            # Check whether saving was successful.
            if success:
                messagebox.showinfo(
                    "Success",
                    "Image saved successfully!"
                )
            else:
                messagebox.showerror(
                    "Error",
                    "Could not save the image."
                )

    # --------------------------------------------------
    # VIDEO PROCESSING TAB
    # --------------------------------------------------

    def setup_video_tab(self):

        # Create a label for the video source.
        ttk.Label(
            self.video_tab,
            text="Video Source (0 = Default Webcam):"
        ).pack(pady=5)

        # Create an input box for the video source.
        self.video_source_entry = ttk.Entry(
            self.video_tab,
            textvariable=self.video_source
        )
        self.video_source_entry.pack(pady=5)

        # Create the Start Video button.
        self.start_video_button = ttk.Button(
            self.video_tab,
            text="Start Video Processing",
            command=self.start_video_processing
        )
        self.start_video_button.pack(pady=10)

        # Create the Stop Video button.
        self.stop_video_button = ttk.Button(
            self.video_tab,
            text="Stop Video Processing",
            command=self.stop_video_processing,
            state=tk.DISABLED
        )
        self.stop_video_button.pack(pady=10)

        # Create the area where webcam frames will appear.
        self.video_label = ttk.Label(self.video_tab)
        self.video_label.pack(expand=True, pady=10)

    # --------------------------------------------------
    # START VIDEO PROCESSING
    # --------------------------------------------------

    def start_video_processing(self):

        # Check whether video processing is already running.
        if self.is_processing_video:
            return

        # Get the source entered by the user.
        source = self.video_source.get().strip()

        # Convert a number such as "0" into an integer.
        # A value such as a video filename remains a string.
        if source.isdigit():
            source = int(source)

        # Open the selected video source.
        self.video_capture = cv.VideoCapture(source)

        # Check whether the video source opened successfully.
        if not self.video_capture.isOpened():

            messagebox.showerror(
                "Error",
                "Could not open the video source."
            )

            self.video_capture.release()
            self.video_capture = None
            return

        # Tell the application to start processing video.
        self.is_processing_video = True

        # Disable Start while video is running.
        self.start_video_button.config(state=tk.DISABLED)

        # Enable Stop while video is running.
        self.stop_video_button.config(state=tk.NORMAL)

        # Start reading video frames.
        self.process_video()

    # --------------------------------------------------
    # PROCESS VIDEO FRAMES
    # --------------------------------------------------

    def process_video(self):

        # Continue only while video processing is active.
        if not self.is_processing_video:
            return

        # Read one frame from the camera or video.
        ret, frame = self.video_capture.read()

        # Check whether a frame was received.
        if not ret:
            self.stop_video_processing()
            return

        # Convert the frame into grayscale.
        gray = cv.cvtColor(
            frame,
            cv.COLOR_BGR2GRAY
        )

        # Detect faces in the grayscale frame.
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor.get(),
            minNeighbors=self.min_neighbors.get(),
            minSize=(
                self.min_size.get(),
                self.min_size.get()
            )
        )

        # Go through every detected face.
        for (x, y, w, h) in faces:

            # Draw a rectangle around the face.
            cv.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (250, 0, 0),
                2
            )

        # Display the current video frame.
        self.show_video_frame(frame)

        # Schedule the next frame.
        # Tkinter will call this method again after 10 milliseconds.
        self.root.after(10, self.process_video)

    # --------------------------------------------------
    # DISPLAY VIDEO FRAME
    # --------------------------------------------------

    def show_video_frame(self, frame):

        # Convert the frame from BGR to RGB.
        cv_img_rgb = cv.cvtColor(
            frame,
            cv.COLOR_BGR2RGB
        )

        # Convert the frame into a Pillow image.
        img_pil = Image.fromarray(cv_img_rgb)

        # Convert the Pillow image into a Tkinter image.
        img_tk = ImageTk.PhotoImage(image=img_pil)

        # Keep a reference to the image.
        self.video_label.imgtk = img_tk

        # Display the frame inside the video label.
        self.video_label.configure(image=img_tk)

    # --------------------------------------------------
    # STOP VIDEO PROCESSING
    # --------------------------------------------------

    def stop_video_processing(self):

        # Tell the application to stop processing video.
        self.is_processing_video = False

        # Release the camera if it exists.
        if self.video_capture is not None:
            self.video_capture.release()
            self.video_capture = None

        # Clear the displayed video frame.
        self.video_label.configure(image="")

        # Enable the Start button again.
        self.start_video_button.config(state=tk.NORMAL)

        # Disable the Stop button.
        self.stop_video_button.config(state=tk.DISABLED)

    # --------------------------------------------------
    # SETTINGS TAB
    # --------------------------------------------------

    def setup_settings_tab(self):

        # Create the Scale Factor label.
        ttk.Label(
            self.settings_tab,
            text="Scale Factor:"
        ).grid(row=0, column=0, padx=10, pady=10)

        # Create the Scale Factor input box.
        ttk.Entry(
            self.settings_tab,
            textvariable=self.scale_factor
        ).grid(row=0, column=1, padx=10, pady=10)

        # Create the Min Neighbors label.
        ttk.Label(
            self.settings_tab,
            text="Min Neighbors:"
        ).grid(row=1, column=0, padx=10, pady=10)

        # Create the Min Neighbors input box.
        ttk.Entry(
            self.settings_tab,
            textvariable=self.min_neighbors
        ).grid(row=1, column=1, padx=10, pady=10)

        # Create the Min Size label.
        ttk.Label(
            self.settings_tab,
            text="Min Size:"
        ).grid(row=2, column=0, padx=10, pady=10)

        # Create the Min Size input box.
        ttk.Entry(
            self.settings_tab,
            textvariable=self.min_size
        ).grid(row=2, column=1, padx=10, pady=10)

        # Create the Save Settings button.
        ttk.Button(
            self.settings_tab,
            text="Save Settings",
            command=self.save_settings
        ).grid(
            row=3,
            column=0,
            columnspan=2,
            padx=10,
            pady=10
        )

    # --------------------------------------------------
    # SAVE SETTINGS
    # --------------------------------------------------

    def save_settings(self):

        # Check that the settings contain valid values.
        try:
            scale = self.scale_factor.get()
            neighbors = self.min_neighbors.get()
            size = self.min_size.get()

            if scale <= 1.0 or neighbors < 1 or size < 1:
                raise ValueError

        except (tk.TclError, ValueError):
            messagebox.showerror(
                "Invalid Settings",
                "Scale Factor must be greater than 1.0. "
                "Min Neighbors and Min Size must be positive numbers."
            )
            return

        # Store the settings in a Python dictionary.
        settings = {
            "scale_factor": scale,
            "min_neighbors": neighbors,
            "min_size": size
        }

        # Open the JSON file in write mode.
        with open("face_detection_settings.json", "w") as f:

            # Save the settings inside the JSON file.
            json.dump(settings, f, indent=4)

        # Show a success message.
        messagebox.showinfo(
            "Success",
            "Settings saved successfully!"
        )

    # --------------------------------------------------
    # LOAD SETTINGS
    # --------------------------------------------------

    def load_settings(self):

        # Try to open the settings file.
        try:
            with open("face_detection_settings.json", "r") as f:

                # Read the saved settings.
                settings = json.load(f)

            # Apply the saved Scale Factor.
            self.scale_factor.set(
                settings.get("scale_factor", 1.1)
            )

            # Apply the saved Min Neighbors.
            self.min_neighbors.set(
                settings.get("min_neighbors", 5)
            )

            # Apply the saved Min Size.
            self.min_size.set(
                settings.get("min_size", 30)
            )

        # If the file does not exist, use the default settings.
        except FileNotFoundError:
            pass

        # Handle invalid JSON or invalid setting values.
        except (json.JSONDecodeError, tk.TclError, ValueError):
            messagebox.showwarning(
                "Settings Warning",
                "Could not load saved settings. Using default values."
            )

    # --------------------------------------------------
    # CLOSE APPLICATION
    # --------------------------------------------------

    def close_app(self):

        # Stop the camera before closing the application.
        self.stop_video_processing()

        # Close the application window.
        self.root.destroy()


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    # Create the main Tkinter window.
    root = tk.Tk()

    # Create the FaceDetectionApp object.
    app = FaceDetectionApp(root)

    # Keep the application running.
    root.mainloop()


# Run the main function when this file is executed directly.
if __name__ == "__main__":
    main()
# Haar Cascade?