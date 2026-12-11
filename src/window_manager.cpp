#include "window_manager.h"
#include <cstdlib>
#include <stdexcept>
#include <glad/glad.h>
#include <GLFW/glfw3.h>

WindowManager::WindowManager(int width, int height, const char* title, bool fullscreen) : width(width), height(height)
{

  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  glfwWindowHint(GLFW_SAMPLES, 4);
  const char* local_wall = std::getenv("VIZ_LOCAL_WALL");
  const bool local = local_wall && std::atoi(local_wall) != 0;
  // GLFW_SCALE_TO_MONITOR makes the framebuffer size change after window
  // creation on HiDPI displays, which flips ImGui's default-font heuristic
  // (bitmap vs vector) after init and trips an assertion in NewFrame.
  // Wall monitors are 1:1, so scaling is not needed.
  glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_FALSE);
  glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);

  if (local) {
    //glfwWindowHintString(GLFW_WAYLAND_APP_ID, "floating");
    //glfwWindowHintString(GLFW_X11_CLASS_NAME, "floating");
    //glfwWindowHintString(GLFW_X11_INSTANCE_NAME, "floating");
  }

  GLFWmonitor* monitor = fullscreen ? glfwGetPrimaryMonitor() : nullptr;
  window = glfwCreateWindow(width, height, title, monitor, nullptr);

  if (!window)
  {
    glfwTerminate();
    throw std::runtime_error("Failed to create window");
  }

  glfwMakeContextCurrent(window);
  //glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_HIDDEN);
  glfwSetFramebufferSizeCallback(window, framebufferSizeCallback);
  glfwSetKeyCallback(window, keyCallback);
}


WindowManager::~WindowManager()
{
  if (window)
  {
    glfwDestroyWindow(window);
  }
}

bool WindowManager::shouldClose() const { return glfwWindowShouldClose(window); }
void WindowManager::setPosition(int x, int y) { if (window) glfwSetWindowPos(window, x, y); }
void WindowManager::pollEvents() const {  glfwPollEvents(); }
void WindowManager::swapBuffers() const {  glfwSwapBuffers(window); }
void WindowManager::framebufferSizeCallback(GLFWwindow* window, int width, int height) 
{
  glViewport(0,0,width,height);
}

void WindowManager::keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods){
  if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS){
    glfwSetWindowShouldClose(window, GLFW_TRUE);
  }
}


