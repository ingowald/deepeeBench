// SPDX-FileCopyrightText: Copyright (c) Ingo Wald
// SPDX-License-Identifier: Apache-2.0

/*! dpmAddRotatedCopy: completes a sector model (e.g., the half-tokamak
    in dpBenchData) by adding a copy of the whole model, rotated
    around the z axis by 360/N degrees, N-1 times (default: N=2, ie
    one copy rotated by 180 degrees: (x,y,z) -> (-x,-y,z), which is
    exact in floating point).

    Two modes:
    - default: every instance gets N-1 additional instances of the
      same object, with the rotation prepended to its transform
      (shares geometry; keeps an instance-per-X structure)
    - --bake : the rotated copies get baked into the vertices of
      additional meshes in the *same* object (keeps a single-instance
      model a single instance); requires identity instance transforms

    Meshes that lie entirely on one of the sector's two cut planes
    (the 'caps' where the sector was cut out of the full model) are by
    default NOT copied: rotated, they would land exactly on the caps of
    the neighboring sector, and create duplicate, coincident surfaces.
    Use --keep-cut-caps to copy them anyway.
*/

#include "miniScene/Scene.h"
#include <cmath>
#include <iostream>
#include <set>

using namespace mini;
using namespace mini::common;

void usage(const std::string &error)
{
  if (!error.empty()) std::cerr << "Error: " << error << "\n\n";
  std::cout << "./dpmAddRotatedCopy in.dpmini -o out.dpmini [--bake] [-n N]\n"
            << "  -n N   : model is a 1/N sector; add N-1 copies rotated about z (default 2)\n"
            << "  --bake : bake rotated copies into meshes of the same object(s)\n"
            << "  --keep-cut-caps : also copy meshes lying on the sector's cut planes\n";
  exit(error.empty() ? 0 : 1);
}

/*! rotation around z by the given multiple of 360/N degrees; uses
    exact values for multiples of 90 degrees */
affine3d rotationZ(int k, int N)
{
  double c, s;
  if ((4*k) % N == 0) {
    static const double cs[4][2] = { {1,0},{0,1},{-1,0},{0,-1} };
    int q = ((4*k/N) % 4 + 4) % 4;
    c = cs[q][0]; s = cs[q][1];
  } else {
    double a = 2.*M_PI*k/N;
    c = std::cos(a); s = std::sin(a);
  }
  return affine3d(LinearSpace3d(vec3d(c,s,0),vec3d(-s,c,0),vec3d(0,0,1)),vec3d(0.));
}

bool isIdentity(const affine3d &x)
{
  return x.l.vx == vec3d(1,0,0) && x.l.vy == vec3d(0,1,0)
    && x.l.vz == vec3d(0,0,1) && x.p == vec3d(0,0,0);
}

/*! whether all of the mesh's vertices (transformed to world space by
    'xfm') lie on one of the sector's cut planes, ie the planes through
    the z axis at azimuth 0 and 360/N degrees */
bool isCutCap(const Mesh::SP &mesh, const affine3d &xfm, int N)
{
  if (mesh->vertices.empty()) return false;
  for (double angle : { 0., 2.*M_PI/N }) {
    const double c = std::cos(angle), s = std::sin(angle);
    bool allOnPlane = true;
    for (auto v : mesh->vertices) {
      const vec3d w = xfmPoint(xfm,v);
      if (std::abs(-s*w.x+c*w.y) > 1e-9*(1.+std::abs(w.x)+std::abs(w.y))) {
        allOnPlane = false; break;
      }
    }
    if (allOnPlane) return true;
  }
  return false;
}

int main(int ac, char **av)
{
  std::string inFileName, outFileName;
  bool bake = false;
  bool keepCutCaps = false;
  int N = 2;
  for (int i=1;i<ac;i++) {
    const std::string arg = av[i];
    if (arg == "-o") outFileName = av[++i];
    else if (arg == "--bake") bake = true;
    else if (arg == "--keep-cut-caps") keepCutCaps = true;
    else if (arg == "-n") N = std::stoi(av[++i]);
    else if (arg == "-h" || arg == "--help") usage("");
    else if (arg[0] != '-' && inFileName.empty()) inFileName = arg;
    else usage("unknown argument '"+arg+"'");
  }
  if (inFileName.empty()) usage("no input file");
  if (outFileName.empty()) usage("no output file (-o)");
  if (N < 2) usage("-n must be at least 2");

  Scene::SP scene = Scene::load(inFileName);
  const std::vector<Instance::SP> origInstances = scene->instances;
  int numCapsSkipped = 0;

  if (bake) {
    std::set<Object::SP> done;
    for (auto inst : origInstances) {
      if (!isIdentity(inst->xfm))
        throw std::runtime_error("--bake requires identity instance transforms");
      if (done.count(inst->object)) continue;
      done.insert(inst->object);
      const std::vector<Mesh::SP> origMeshes = inst->object->meshes;
      for (int k=1;k<N;k++) {
        affine3d rot = rotationZ(k,N);
        for (auto mesh : origMeshes) {
          if (!keepCutCaps && isCutCap(mesh,inst->xfm,N)) { numCapsSkipped++; continue; }
          Mesh::SP copy = std::make_shared<Mesh>(*mesh);
          for (auto &v : copy->vertices) v = xfmPoint(rot,v);
          for (auto &n : copy->normals)  n = vec3f(xfmVector(rot,vec3d(n)));
          inst->object->meshes.push_back(copy);
        }
      }
    }
  } else {
    for (int k=1;k<N;k++) {
      affine3d rot = rotationZ(k,N);
      for (auto inst : origInstances) {
        if (!keepCutCaps) {
          int numCaps = 0;
          for (auto mesh : inst->object->meshes)
            numCaps += isCutCap(mesh,inst->xfm,N);
          if (numCaps == (int)inst->object->meshes.size()) { numCapsSkipped += numCaps; continue; }
          if (numCaps > 0)
            throw std::runtime_error("an instance mixes cut-cap and other meshes; "
                                     "can't skip just the caps without --bake");
        }
        scene->instances.push_back(Instance::create(inst->object,rot*inst->xfm));
      }
    }
  }

  std::cout << "skipped " << numCapsSkipped << " cut-cap mesh copies" << std::endl;
  std::cout << "saving " << scene->instances.size() << " instances to "
            << outFileName << std::endl;
  scene->save(outFileName);
  return 0;
}
