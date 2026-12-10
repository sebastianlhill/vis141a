#pragma once 
#include <glad/glad.h>
#include <GLFW/glfw3.h>

class WindowManager 
{
  public:
    WindowManager(int width, int height, const char* title, bool fullscreen = false);;
    ~WindowManager();

    bool shouldClose() const;
    void setPosition(int x, int y);
    void pollEvents() const;
    void swapBuffers() const;

    GLFWwindow* getWindow() const {return window;}


  private:
    GLFWwindow* window;
    int width;
    int height;
    static void framebufferSizeCallback(GLFWwindow* window, int width, int height);
    static void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods);

};
