#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <limits>
#include <GL/glew.h>
#include <GLFW/glfw3.h>
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

struct TriFace { int a,b,c; };
static void framebuffer_size_callback(GLFWwindow* window, int width, int height){ glViewport(0,0,width,height); }

bool load_smf(const std::string &path, std::vector<glm::vec3>& verts, std::vector<TriFace>& faces){
    std::ifstream in(path);
    if(!in) return false;
    std::string line;
    while(std::getline(in, line)){
        if(line.empty()) continue;
        size_t p = line.find_first_not_of(" \t\r\n");
        if(p == std::string::npos) continue;
        if(line[p] == '#') continue;
        std::istringstream iss(line.substr(p));
        std::string tag; iss >> tag;
        if(tag == "v"){
            float x,y,z; if(!(iss >> x >> y >> z)) continue;
            verts.emplace_back(x,y,z);
        } else if(tag == "f"){
            int a,b,c; if(!(iss >> a >> b >> c)) continue;
            faces.push_back({a,b,c});
        }
    }
    if(verts.empty() || faces.empty()) return false;
    int maxIdx=-1,minIdx=std::numeric_limits<int>::max();
    for(const auto &f:faces){
        maxIdx=std::max(maxIdx,std::max(f.a,std::max(f.b,f.c)));
        minIdx=std::min(minIdx,std::min(f.a,std::min(f.b,f.c)));
    }
    if(minIdx >= 1 && maxIdx == (int)verts.size()){
        for(auto &f:faces){ f.a--; f.b--; f.c--; }
    } else if(minIdx < 0 || maxIdx >= (int)verts.size()){
        return false;
    }
    for(const auto &f:faces){
        if(f.a<0||f.a>=(int)verts.size()||f.b<0||f.b>=(int)verts.size()||f.c<0||f.c>=(int)verts.size())
            return false;
    }
    return true;
}

GLuint compileShader(GLenum type,const char*src){
    GLuint s=glCreateShader(type);
    glShaderSource(s,1,&src,nullptr);
    glCompileShader(s);
    GLint ok; glGetShaderiv(s,GL_COMPILE_STATUS,&ok);
    if(!ok){
        GLint len=0; glGetShaderiv(s,GL_INFO_LOG_LENGTH,&len);
        std::string buf(len, '\0');
        glGetShaderInfoLog(s,len,nullptr,&buf[0]);
        std::cerr << "Shader compile error: " << buf << "\n";
        glDeleteShader(s);
        return 0;
    }
    return s;
}

bool linkProgram(GLuint prog){
    GLint ok;
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if(!ok){
        GLint len=0; glGetProgramiv(prog,GL_INFO_LOG_LENGTH,&len);
        std::string buf(len, '\0');
        glGetProgramInfoLog(prog, len, nullptr, &buf[0]);
        std::cerr << "Program link error: " << buf << "\n";
        return false;
    }
    return true;
}

const char* vs_src = R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aFaceNormal;
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform mat3 uNormalMat;
flat out vec3 vColor;
void main(){
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vec3 n = normalize(uNormalMat * aFaceNormal);
    vColor = abs(n);
    gl_Position = uProj * uView * worldPos;
}
)";

const char* fs_src = R"(
#version 330 core
flat in vec3 vColor;
out vec4 FragColor;
void main(){
    FragColor = vec4(clamp(vColor, 0.0, 1.0), 1.0);
}
)";

int main(int argc,char**argv){
    if(argc<2){ std::cerr<<"Usage: "<<argv[0]<<" <model.smf>\n"; return -1; }
    std::string path = argv[1];
    std::vector<glm::vec3> verts;
    std::vector<TriFace> faces;
    if(!load_smf(path, verts, faces)){ std::cerr<<"Failed to load SMF or invalid file\n"; return -1; }
    if(faces.size() < 100){ std::cerr<<"Model must have at least 100 triangles\n"; return -1; }

    std::vector<float> buf;
    buf.reserve(faces.size()*3*6);
    for(const auto &f: faces){
        glm::vec3 A = verts[f.a];
        glm::vec3 B = verts[f.b];
        glm::vec3 C = verts[f.c];
        glm::vec3 n = glm::cross(B - A, C - A);
        if(glm::length(n) < 1e-9f) n = glm::vec3(0.0f,0.0f,1.0f);
        else n = glm::normalize(n);
        for(int vi=0; vi<3; ++vi){
            glm::vec3 p = (vi==0?A:(vi==1?B:C));
            buf.push_back(p.x); buf.push_back(p.y); buf.push_back(p.z);
            buf.push_back(n.x); buf.push_back(n.y); buf.push_back(n.z);
        }
    }

    glm::vec3 minB(1e9f), maxB(-1e9f), centroid(0.0f);
    for(auto &v : verts){ centroid += v; minB = glm::min(minB, v); maxB = glm::max(maxB, v); }
    centroid /= (float)verts.size();
    glm::vec3 ext = maxB - minB;
    float maxExt = std::max(std::max(ext.x, ext.y), ext.z);
    float modelScale = maxExt > 0.0f ? 2.0f / maxExt : 1.0f;

    if(!glfwInit()) return -1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,3);
    glfwWindowHint(GLFW_OPENGL_PROFILE,GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* window = glfwCreateWindow(1280,800,"Part1 - Flat Shading",nullptr,nullptr);
    if(!window){ glfwTerminate(); return -1; }
    glfwMakeContextCurrent(window);
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);
    glewExperimental = GL_TRUE;
    if(glewInit() != GLEW_OK){ glfwDestroyWindow(window); glfwTerminate(); return -1; }
    glGetError();
    glfwSwapInterval(1);
    glfwSetInputMode(window, GLFW_STICKY_KEYS, GLFW_TRUE);
    glfwSetKeyCallback(window, [](GLFWwindow* w, int key, int scancode, int action, int mods){
        if(key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) glfwSetWindowShouldClose(w, GLFW_TRUE);
    });
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);

    GLuint vao=0, vbo=0;
    glGenVertexArrays(1,&vao);
    glGenBuffers(1,&vbo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, buf.size()*sizeof(float), buf.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,6*sizeof(float),(void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1,3,GL_FLOAT,GL_FALSE,6*sizeof(float),(void*)(3*sizeof(float)));
    glBindVertexArray(0);

    GLuint vs = compileShader(GL_VERTEX_SHADER, vs_src);
    if(!vs){ glDeleteBuffers(1,&vbo); glDeleteVertexArrays(1,&vao); glfwDestroyWindow(window); glfwTerminate(); return -1; }
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, fs_src);
    if(!fs){ glDeleteShader(vs); glDeleteBuffers(1,&vbo); glDeleteVertexArrays(1,&vao); glfwDestroyWindow(window); glfwTerminate(); return -1; }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs); glAttachShader(prog, fs);
    if(!linkProgram(prog)){ glDeleteShader(vs); glDeleteShader(fs); glDeleteProgram(prog); glDeleteBuffers(1,&vbo); glDeleteVertexArrays(1,&vao); glfwDestroyWindow(window); glfwTerminate(); return -1; }
    glDeleteShader(vs); glDeleteShader(fs);

    GLint locModel = glGetUniformLocation(prog,"uModel");
    GLint locView  = glGetUniformLocation(prog,"uView");
    GLint locProj  = glGetUniformLocation(prog,"uProj");
    GLint locNormalMat = glGetUniformLocation(prog,"uNormalMat");

    float tTheta=0.0f, tRad=2.5f/modelScale, tH=0.0f;
    float cTheta=tTheta, cRad=tRad, cH=tH;
    bool persp = true;
    bool zUp = true;
    bool wire = false;
    double last = glfwGetTime();
    const float rotSpeedDeg = 60.0f;
    const float zoomSpeed = 1.0f;
    const float heightSpeed = 0.6f;

    GLsizei vertexCount = (GLsizei)(buf.size() / 6);
    std::cout<<"Controls: A/D rotate, W/S zoom, Q/E height, P toggle projection, T toggle wire, O toggle zUp, R reset\n";

    while(!glfwWindowShouldClose(window)){
        glfwPollEvents();
        double now = glfwGetTime();
        double dt = now - last; last = now;
        if(dt <= 0.0) dt = 1.0/60.0;

        if(glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) tTheta -= glm::radians(rotSpeedDeg) * (float)dt;
        if(glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) tTheta += glm::radians(rotSpeedDeg) * (float)dt;
        if(glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) tRad = std::max(0.01f, tRad - zoomSpeed * (float)dt);
        if(glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) tRad = std::min(10000.0f, tRad + zoomSpeed * (float)dt);
        if(glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) tH += heightSpeed * (float)dt;
        if(glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) tH -= heightSpeed * (float)dt;
        static bool pWas=false;
        if(glfwGetKey(window, GLFW_KEY_P) == GLFW_PRESS){ if(!pWas){ persp = !persp; pWas = true; } } else pWas = false;
        static bool tWas=false;
        if(glfwGetKey(window, GLFW_KEY_T) == GLFW_PRESS){ if(!tWas){ wire = !wire; tWas = true; } } else tWas = false;
        static bool oWas=false;
        if(glfwGetKey(window, GLFW_KEY_O) == GLFW_PRESS){ if(!oWas){ zUp = !zUp; oWas = true; } } else oWas = false;
        if(glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS){ tTheta = 0.0f; tRad = 2.5f/modelScale; tH = 0.0f; }

        float smooth = std::clamp(4.0f * (float)dt, 0.0f, 1.0f);
        cTheta = cTheta + (tTheta - cTheta) * smooth;
        cRad   = cRad   + (tRad   - cRad)   * smooth;
        cH     = cH     + (tH     - cH)     * smooth;

        if(wire) glPolygonMode(GL_FRONT_AND_BACK, GL_LINE); else glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);

        int wW,wH; glfwGetFramebufferSize(window,&wW,&wH);
        float asp = wH==0 ? 1.0f : (float)wW / (float)wH;

        glm::vec3 eye, up;
        if(zUp){
            eye.x = centroid.x + cRad * cos(cTheta);
            eye.y = centroid.y + cRad * sin(cTheta);
            eye.z = centroid.z + cH;
            up = glm::vec3(0.0f, 0.0f, 1.0f);
        } else {
            eye.x = centroid.x + cRad * cos(cTheta);
            eye.y = centroid.y + cH;
            eye.z = centroid.z + cRad * sin(cTheta);
            up = glm::vec3(0.0f, 1.0f, 0.0f);
        }

        glm::mat4 view = glm::lookAt(eye, centroid, up);
        glm::mat4 proj;
        if(persp) proj = glm::perspective(glm::radians(45.0f), asp, 0.01f, 1000.0f);
        else {
            float s = std::max(1.0f, (maxExt * 0.6f) * 1.2f);
            proj = glm::ortho(-s * asp, s * asp, -s, s, -1000.0f, 1000.0f);
        }

        glm::mat4 model(1.0f);
        model = glm::scale(model, glm::vec3(modelScale));
        model = glm::translate(model, -centroid);

        glm::mat3 normalMat = glm::transpose(glm::inverse(glm::mat3(model)));

        glClearColor(0.12f,0.12f,0.12f,1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glUseProgram(prog);
        glUniformMatrix4fv(locModel,1,GL_FALSE,glm::value_ptr(model));
        glUniformMatrix4fv(locView,1,GL_FALSE,glm::value_ptr(view));
        glUniformMatrix4fv(locProj,1,GL_FALSE,glm::value_ptr(proj));
        glUniformMatrix3fv(locNormalMat,1,GL_FALSE,glm::value_ptr(normalMat));

        glBindVertexArray(vao);
        glDrawArrays(GL_TRIANGLES, 0, vertexCount);
        glBindVertexArray(0);

        std::string title = std::string("Part1 | Projection: ") + (persp ? "Perspective" : "Orthographic");
        glfwSetWindowTitle(window, title.c_str());

        glfwSwapBuffers(window);
    }

    glDeleteProgram(prog);
    glDeleteBuffers(1,&vbo);
    glDeleteVertexArrays(1,&vao);
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
