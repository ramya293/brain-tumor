import numpy as np
import tensorflow as tf

def generate_grad_cam(model, image, layer_name='conv3'):
    img = tf.convert_to_tensor(image[np.newaxis,...], dtype=tf.float32)
    grad_model = tf.keras.models.Model(inputs=model.inputs,
                                       outputs=[model.get_layer(layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_out, pred = grad_model(img)
        loss = pred[:, tf.argmax(pred[0])]
    grads = tape.gradient(loss, conv_out)[0]
    conv = conv_out[0]
    weights = tf.reduce_mean(grads, axis=(0,1))
    cam = np.zeros(conv.shape[:2], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * conv[:,:,i]
    cam = np.maximum(cam, 0)
    cam = cam / (np.max(cam)+1e-8)
    cam = tf.image.resize(cam[...,tf.newaxis], image.shape[:2])
    return cam.numpy().squeeze()
