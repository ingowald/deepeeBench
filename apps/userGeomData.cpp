// SPDX-FileCopyrightText: Copyright (c) Ingo Wald
// SPDX-License-Identifier: Apache-2.0

/*! dpmUserGeomData: reads a .dpmini file (any format version), and
    writes it out again in the current format version - optionally
    after setting the meshes' userGeomData values from a text file,
    and/or dumping information about the meshes.

    Meshes are numbered in a fixed order: objects in the order they
    first appear in the scene's instances, then each object's meshes
    in order. A mesh that's shared by several instances (or objects)
    only gets the number of its first appearance.

    ./dpmUserGeomData in.dpmini [-o out.dpmini]
        [--set values.txt]    # lines "<meshIndex> <uint64 value>"; unlisted meshes keep their value
        [--dump meshes.txt]   # one line per mesh: index, #tris, #verts, userGeomData,
                              # then its first triangle's three vertices (%.17g)
*/

#include "miniScene/Scene.h"
#include <cinttypes>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>

using namespace mini;
using namespace mini::common;

void usage(const std::string &error)
{
  if (!error.empty()) std::cerr << "Error: " << error << "\n\n";
  std::cout << "./dpmUserGeomData in.dpmini [-o out.dpmini] [--set values.txt] [--dump meshes.txt]\n";
  exit(error.empty() ? 0 : 1);
}

int main(int ac, char **av)
{
  std::string inFileName, outFileName, setFileName, dumpFileName;
  for (int i=1;i<ac;i++) {
    const std::string arg = av[i];
    if (arg == "-o") outFileName = av[++i];
    else if (arg == "--set") setFileName = av[++i];
    else if (arg == "--dump") dumpFileName = av[++i];
    else if (arg == "-h" || arg == "--help") usage("");
    else if (arg[0] != '-' && inFileName.empty()) inFileName = arg;
    else usage("unknown argument '"+arg+"'");
  }
  if (inFileName.empty()) usage("no input file");

  Scene::SP scene = Scene::load(inFileName);

  // fixed mesh numbering (see above)
  std::vector<Mesh::SP> meshes;
  std::set<Object::SP> seenObjects;
  std::set<Mesh::SP>   seenMeshes;
  for (auto inst : scene->instances) {
    if (!inst || !inst->object || seenObjects.count(inst->object)) continue;
    seenObjects.insert(inst->object);
    for (auto mesh : inst->object->meshes)
      if (mesh && !seenMeshes.count(mesh)) {
        seenMeshes.insert(mesh);
        meshes.push_back(mesh);
      }
  }
  std::cout << "#dpmUserGeomData: " << meshes.size() << " unique meshes" << std::endl;

  if (!setFileName.empty()) {
    std::ifstream in(setFileName);
    if (!in.good()) usage("could not open '"+setFileName+"'");
    std::string line;
    int numSet = 0;
    while (std::getline(in,line)) {
      if (line.empty() || line[0] == '#') continue;
      std::istringstream ls(line);
      long long meshIndex; unsigned long long value;
      if (!(ls >> meshIndex >> value))
        usage("bad line in '"+setFileName+"': "+line);
      if (meshIndex < 0 || meshIndex >= (long long)meshes.size())
        usage("mesh index out of range in '"+setFileName+"': "+line);
      meshes[meshIndex]->userGeomData = (uint64_t)value;
      numSet++;
    }
    std::cout << "#dpmUserGeomData: set userGeomData of " << numSet << " meshes" << std::endl;
  }

  if (!dumpFileName.empty()) {
    FILE *out = fopen(dumpFileName.c_str(),"w");
    if (!out) usage("could not open '"+dumpFileName+"'");
    for (size_t i=0;i<meshes.size();i++) {
      auto mesh = meshes[i];
      fprintf(out,"%zu %zu %zu %" PRIu64,
              i,mesh->indices.size(),mesh->vertices.size(),mesh->userGeomData);
      if (!mesh->indices.empty()) {
        vec3i t = mesh->indices[0];
        for (int v : { t.x, t.y, t.z }) {
          vec3d p = mesh->vertices[v];
          fprintf(out," %.17g %.17g %.17g",p.x,p.y,p.z);
        }
      }
      fprintf(out,"\n");
    }
    fclose(out);
  }

  if (!outFileName.empty()) {
    std::cout << "#dpmUserGeomData: saving to " << outFileName << std::endl;
    scene->save(outFileName);
  }
  return 0;
}
