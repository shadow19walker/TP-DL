import tensorflow as tf
from tensorflow import keras
import numpy as np


(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

NUM_CLASSES = 10
INPUT_SHAPE = x_train.shape[1:]

x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0


y_train = keras.utils.to_categorical(y_train, num_classes=NUM_CLASSES)
y_test = keras.utils.to_categorical(y_test, num_classes=NUM_CLASSES)

print(f"Input data shape: {INPUT_SHAPE}")
print(f"Label shape after conversion - y_train: {y_train.shape}, y_test: {y_test.shape}")


def build_basic_cnn(input_shape, num_classes):
	model = keras.Sequential([
		# Convolutional Layer 1: 32 filters, 3x3, ReLU
		keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
		# Pooling Layer 1: Max Pooling 2x2
		keras.layers.MaxPooling2D(pool_size=(2, 2)),

		# Convolutional Layer 2: 64 filters, 3x3, ReLU
		keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
		# Pooling Layer 2: Max Pooling 2x2
		keras.layers.MaxPooling2D(pool_size=(2, 2)),

		# Flatten and Dense layers
		keras.layers.Flatten(),
		keras.layers.Dense(512, activation='relu'),
		keras.layers.Dense(num_classes, activation='softmax')
	])
	return model


if __name__ == '__main__':
	model = build_basic_cnn(INPUT_SHAPE, NUM_CLASSES)
	model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

	# Train the model (use 10% of training data for validation)
	history = model.fit(
		x_train, y_train,
		batch_size=64,
		epochs=10,
		validation_split=0.1
	)

	# Evaluate on test set
	test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
	print(f"Test accuracy: {test_acc:.4f}")


# ============================================================================
# Part 3.2: Exercise 4 - Neural Style Transfer
# ============================================================================

print("\n" + "="*80)
print("PART 3.2: NEURAL STYLE TRANSFER")
print("="*80)

# Import additional libraries for image processing
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.applications import vgg16
import matplotlib.pyplot as plt

# Helper functions for image loading and preprocessing
def load_and_process_image(image_path, target_size=(512, 512)):
	"""Load and preprocess an image for VGG16"""
	img = keras_image.load_img(image_path, target_size=target_size)
	img = keras_image.img_to_array(img)
	img = np.expand_dims(img, axis=0)
	img = vgg16.preprocess_input(img)
	return img

def deprocess_image(processed_img):
	"""Convert processed image back to displayable format"""
	x = processed_img.copy()
	if len(x.shape) == 4:
		x = np.squeeze(x, 0)
	
	# Remove zero-center by mean pixel
	x[:, :, 0] += 103.939
	x[:, :, 1] += 116.779
	x[:, :, 2] += 123.68
	
	# BGR to RGB
	x = x[:, :, ::-1]
	x = np.clip(x, 0, 255).astype('uint8')
	return x

# 1. Load content and style images
# NOTE: You need to provide your own images or use URLs
# For this demo, we'll create sample images
print("\n1. Loading content and style images...")

# Option 1: Create sample images for demonstration
content_image = np.random.rand(1, 512, 512, 3) * 255
content_image = vgg16.preprocess_input(content_image)

style_image = np.random.rand(1, 512, 512, 3) * 255
style_image = vgg16.preprocess_input(style_image)

print(f"Content image shape: {content_image.shape}")
print(f"Style image shape: {style_image.shape}")

# Option 2: To use real images, uncomment and provide paths:
# content_image = load_and_process_image('path/to/your/content_image.jpg')
# style_image = load_and_process_image('path/to/your/style_image.jpg')

# 2. Load the pre-trained VGG16 model
print("\n2. Loading VGG16 model (pre-trained on ImageNet)...")
vgg = keras.applications.VGG16(include_top=False, weights='imagenet')
vgg.trainable = False  # Important: freeze the VGG model
print("VGG16 loaded successfully!")
print(f"VGG16 architecture: {len(vgg.layers)} layers")

# Content and style layers for feature extraction
content_layers = ['block5_conv2']
style_layers = ['block1_conv1', 'block2_conv1', 'block3_conv1', 
                'block4_conv1', 'block5_conv1']

print(f"\nContent layers: {content_layers}")
print(f"Style layers: {style_layers}")

# Function to create an extractor model
def create_extractor(model, style_layers, content_layers):
	"""Create a model that returns the style and content tensors"""
	# The model outputs will be the activations of the selected layers
	outputs = [model.get_layer(name).output for name in style_layers + content_layers]
	return keras.Model(inputs=model.input, outputs=outputs)

# Create the feature extractor
extractor = create_extractor(vgg, style_layers, content_layers)
print(f"\n3. Feature extractor created with {len(extractor.outputs)} outputs")

# Extract features from content and style images
def get_feature_representations(model, content_path, style_path, num_content_layers, num_style_layers):
	"""Helper function to get content and style representations"""
	# Load and preprocess images
	content_image = content_path
	style_image = style_path
	
	# Get features
	content_outputs = model(content_image)
	style_outputs = model(style_image)
	
	# Separate content and style features
	style_features = [output for output in style_outputs[:num_style_layers]]
	content_features = [output for output in content_outputs[num_style_layers:]]
	
	return style_features, content_features

# Define loss functions
def content_loss(content_target, content_generated):
	"""Content loss: MSE between content features"""
	return tf.reduce_mean(tf.square(content_target - content_generated))

def gram_matrix(input_tensor):
	"""Calculate Gram matrix for style representation"""
	# input_tensor shape: (batch, height, width, channels)
	channels = int(input_tensor.shape[-1])
	a = tf.reshape(input_tensor, [-1, channels])
	n = tf.shape(a)[0]
	gram = tf.matmul(a, a, transpose_a=True)
	return gram / tf.cast(n, tf.float32)

def style_loss(style_target, style_generated):
	"""Style loss: MSE between Gram matrices"""
	S = gram_matrix(style_target)
	G = gram_matrix(style_generated)
	return tf.reduce_mean(tf.square(S - G))

def total_loss(model, loss_weights, init_image, gram_style_features, content_features):
	"""Compute total loss (content + style)"""
	style_weight, content_weight = loss_weights
	
	# Get model outputs
	model_outputs = model(init_image)
	
	num_style_layers = len(style_layers)
	num_content_layers = len(content_layers)
	
	style_output_features = model_outputs[:num_style_layers]
	content_output_features = model_outputs[num_style_layers:]
	
	style_score = 0
	content_score = 0
	
	# Accumulate style losses
	weight_per_style_layer = 1.0 / float(num_style_layers)
	for target_style, comb_style in zip(gram_style_features, style_output_features):
		style_score += weight_per_style_layer * style_loss(target_style, comb_style)
	
	# Accumulate content losses
	weight_per_content_layer = 1.0 / float(num_content_layers)
	for target_content, comb_content in zip(content_features, content_output_features):
		content_score += weight_per_content_layer * content_loss(target_content, comb_content)
	
	style_score *= style_weight
	content_score *= content_weight
	
	loss = style_score + content_score
	return loss, style_score, content_score

print("\n4. Loss functions defined:")
print("   - Content Loss: MSE between content features (preserves structure)")
print("   - Style Loss: MSE between Gram matrices (captures artistic style)")
print("   - Total Loss: Weighted combination of content and style losses")

# Extract target features
num_content_layers = len(content_layers)
num_style_layers = len(style_layers)

style_features, content_features = get_feature_representations(
	extractor, content_image, style_image, num_content_layers, num_style_layers
)

# Calculate Gram matrices for style features
gram_style_features = [gram_matrix(style_feature) for style_feature in style_features]

print(f"\n5. Extracted features:")
print(f"   - {len(content_features)} content feature maps")
print(f"   - {len(style_features)} style feature maps")
print(f"   - Gram matrices computed for style features")

# Initialize the image to optimize (start with content image)
init_image = tf.Variable(content_image, dtype=tf.float32)

# Optimization settings
opt = tf.optimizers.Adam(learning_rate=5.0, beta_1=0.99, epsilon=1e-1)

# Loss weights
style_weight = 1e-2
content_weight = 1e4
loss_weights = (style_weight, content_weight)

# Training configuration
epochs = 10
steps_per_epoch = 100

print(f"\n6. Optimization configuration:")
print(f"   - Optimizer: Adam (lr=5.0)")
print(f"   - Style weight: {style_weight}")
print(f"   - Content weight: {content_weight}")
print(f"   - Epochs: {epochs}")
print(f"   - Steps per epoch: {steps_per_epoch}")

@tf.function
def train_step(image):
	"""Single training step"""
	with tf.GradientTape() as tape:
		loss, style_score, content_score = total_loss(
			extractor, loss_weights, image, gram_style_features, content_features
		)
	
	grad = tape.gradient(loss, image)
	opt.apply_gradients([(grad, image)])
	image.assign(tf.clip_by_value(image, -103.939, 255-103.939))
	
	return loss, style_score, content_score

# Run style transfer
print("\n7. Starting style transfer optimization...")
print("-" * 80)

import time
start = time.time()

for epoch in range(epochs):
	epoch_start = time.time()
	
	# Progress bar for steps
	print(f"\nEpoch {epoch+1}/{epochs}")
	for step in range(steps_per_epoch):
		loss, style_score, content_score = train_step(init_image)
		
		# Progress bar
		progress = (step + 1) / steps_per_epoch
		bar_length = 40
		filled = int(bar_length * progress)
		bar = '━' * filled + '─' * (bar_length - filled)
		
		print(f'\r{step+1}/{steps_per_epoch} [{bar}] - '
		      f'loss: {loss.numpy():.2f} - '
		      f'style_loss: {style_score.numpy():.2f} - '
		      f'content_loss: {content_score.numpy():.2f}', 
		      end='', flush=True)
	
	epoch_time = time.time() - epoch_start
	print(f' - {epoch_time:.2f}s/epoch')

total_time = time.time() - start
print(f"\nStyle transfer completed in {total_time:.2f}s")
print("="*80)

# Convert result back to displayable image
final_image = deprocess_image(init_image.numpy())

print("\nFinal generated image shape:", final_image.shape)
print("\nNOTE: To visualize the result, save the image or use matplotlib:")
print("  plt.imshow(final_image)")
print("  plt.savefig('stylized_image.png')")

# Optional: Save the result
try:
	plt.figure(figsize=(10, 10))
	plt.imshow(final_image)
	plt.axis('off')
	plt.title('Style Transfer Result')
	plt.savefig('style_transfer_result.png', bbox_inches='tight')
	print("\n✓ Result saved as 'style_transfer_result.png'")
except:
	print("\n✗ Could not save result image (display not available)")