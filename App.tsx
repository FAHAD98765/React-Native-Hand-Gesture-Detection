import React, { useEffect, useState } from 'react';

import {
  StyleSheet,
  Text,
  View,
  PermissionsAndroid,
  Platform,
} from 'react-native';

import {
  Camera,
  useCameraDevice,
  useFrameProcessor,
  VisionCameraProxy,
} from 'react-native-vision-camera';

import { Worklets } from 'react-native-worklets-core';

import Svg, {
  Circle,
  Line,
} from 'react-native-svg';


const plugin =
  VisionCameraProxy.initFrameProcessorPlugin(
    'detectHandLandmarks',
    {}
  );


// ============================================================
// HAND CONNECTIONS
// ============================================================

const CONNECTIONS: [number, number][] = [

  // Thumb
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],

  // Index
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],

  // Middle
  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],

  // Ring
  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],

  // Pinky
  [13, 17],
  [17, 18],
  [18, 19],
  [19, 20],

  // Palm
  [0, 17],
];


type Landmark = {
  x: number;
  y: number;
  z: number;
};


// ============================================================
// GESTURE
// ============================================================

function classifyGesture(
  landmarks: Landmark[]
): string {

  if (
    !landmarks ||
    landmarks.length !== 21
  ) {
    return 'No Hand';
  }


  const isFingerUp = (
    tip: number,
    pip: number
  ) => {

    return (
      landmarks[tip].y <
      landmarks[pip].y
    );
  };


  const thumbUp =
    landmarks[4].y <
    landmarks[2].y;


  const indexUp =
    isFingerUp(8, 6);

  const middleUp =
    isFingerUp(12, 10);

  const ringUp =
    isFingerUp(16, 14);

  const pinkyUp =
    isFingerUp(20, 18);


  const count =
    [
      indexUp,
      middleUp,
      ringUp,
      pinkyUp,
    ].filter(Boolean).length;


  if (
    count === 0 &&
    !thumbUp
  ) {
    return 'Fist';
  }


  if (
    count === 4 &&
    thumbUp
  ) {
    return 'Open Palm';
  }


  if (
    indexUp &&
    middleUp &&
    !ringUp &&
    !pinkyUp
  ) {
    return 'Peace Sign';
  }


  if (
    thumbUp &&
    count === 0
  ) {
    return 'Thumbs Up';
  }


  return 'Unknown';
}


// ============================================================
// SMOOTH LANDMARKS
// ============================================================

function smoothLandmarks(
  previous: Landmark[],
  current: Landmark[],
  alpha = 0.55
): Landmark[] {

  if (
    previous.length !== 21 ||
    current.length !== 21
  ) {
    return current;
  }


  return current.map(
    (point, index) => {

      const old =
        previous[index];


      return {

        x:
          old.x +
          (point.x - old.x) *
            alpha,

        y:
          old.y +
          (point.y - old.y) *
            alpha,

        z:
          old.z +
          (point.z - old.z) *
            alpha,
      };
    }
  );
}


// ============================================================
// APP
// ============================================================

export default function App(): React.JSX.Element {

  const [
    hasPermission,
    setHasPermission,
  ] = useState(false);


  const [
    landmarks,
    setLandmarks,
  ] = useState<Landmark[]>([]);


  const [
    gesture,
    setGesture,
  ] = useState('No Hand');


  const [
    confidence,
    setConfidence,
  ] = useState(0);


  const device =
    useCameraDevice('front');


  // ==========================================================
  // CAMERA PERMISSION
  // ==========================================================

  useEffect(() => {

    const requestPermission =
      async () => {

        if (
          Platform.OS === 'android'
        ) {

          const result =
            await PermissionsAndroid.request(
              PermissionsAndroid.PERMISSIONS.CAMERA
            );


          setHasPermission(
            result ===
              PermissionsAndroid.RESULTS.GRANTED
          );

        } else {

          setHasPermission(true);
        }
      };


    requestPermission();

  }, []);


  // ==========================================================
  // JS RESULT HANDLER
  // ==========================================================

  const updateResults =
    Worklets.createRunOnJS(
      (
        newLandmarks: Landmark[],
        newConfidence: number
      ) => {

        if (
          newLandmarks.length !== 21
        ) {

          setLandmarks([]);

          setConfidence(0);

          setGesture('No Hand');

          return;
        }


        setLandmarks(
          previous => {

            const smoothed =
              smoothLandmarks(
                previous,
                newLandmarks,
                0.55
              );


            return smoothed;
          }
        );


        setConfidence(
          newConfidence
        );


        setGesture(
          classifyGesture(
            newLandmarks
          )
        );
      }
    );


  // ==========================================================
  // FRAME PROCESSOR
  // ==========================================================

  const frameProcessor =
    useFrameProcessor(
      (frame) => {

        'worklet';


        if (!plugin) {

          console.log(
            'Hand landmark plugin not found'
          );

          return;
        }


        try {

          const result =
            plugin.call(frame);


          if (
            result &&
            (result as any).confidence > 0.5
          ) {

            updateResults(
              (result as any).landmarks,
              (result as any).confidence
            );

          } else {

            updateResults(
              [],
              0
            );
          }

        } catch (error) {

          console.log(
            'Frame processor error',
            error
          );
        }
      },
      [updateResults]
    );


  // ==========================================================
  // PERMISSION SCREEN
  // ==========================================================

  if (!hasPermission) {

    return (
      <View style={styles.centered}>

        <Text style={styles.infoText}>
          Camera permission required
        </Text>

      </View>
    );
  }


  // ==========================================================
  // CAMERA NOT FOUND
  // ==========================================================

  if (!device) {

    return (
      <View style={styles.centered}>

        <Text style={styles.infoText}>
          No camera device found
        </Text>

      </View>
    );
  }


  // ==========================================================
  // CAMERA UI
  // ==========================================================

  return (

    <View style={styles.container}>

      <Camera
        style={StyleSheet.absoluteFill}
        device={device}
        isActive={true}
        frameProcessor={frameProcessor}
      />


      {/* =====================================================
          HAND SKELETON
      ===================================================== */}

      {landmarks.length === 21 && (

        <Svg
          style={StyleSheet.absoluteFill}
          pointerEvents="none"
        >

          {/* -----------------------------------------------
              Skeleton lines
          ----------------------------------------------- */}

          {CONNECTIONS.map(
            ([start, end], index) => (

              <Line
                key={`line-${index}`}

                x1={`${landmarks[start].x * 100}%`}
                y1={`${landmarks[start].y * 100}%`}

                x2={`${landmarks[end].x * 100}%`}
                y2={`${landmarks[end].y * 100}%`}

                stroke="#00FF88"

                strokeWidth="3"

                strokeLinecap="round"
              />
            )
          )}


          {/* -----------------------------------------------
              Landmark points
          ----------------------------------------------- */}

          {landmarks.map(
            (point, index) => (

              <Circle
                key={`point-${index}`}

                cx={`${point.x * 100}%`}
                cy={`${point.y * 100}%`}

                r="5"

                fill="#FFFFFF"

                stroke="#00FF88"

                strokeWidth="2"
              />
            )
          )}

        </Svg>
      )}


      {/* =====================================================
          STATUS
      ===================================================== */}

      <View style={styles.statusContainer}>

        <View style={styles.statusBadge}>

          <View
            style={[
              styles.statusDot,
              {
                backgroundColor:
                  landmarks.length === 21
                    ? '#00FF88'
                    : '#FF4444',
              },
            ]}
          />

          <Text style={styles.statusText}>

            {landmarks.length === 21
              ? 'HAND DETECTED'
              : 'SEARCHING...'}

          </Text>

        </View>


        <Text style={styles.gestureText}>
          {gesture}
        </Text>


        <Text style={styles.confidenceText}>

          Confidence{' '}
          {(confidence * 100).toFixed(0)}%

        </Text>

      </View>

    </View>
  );
}


// ============================================================
// STYLES
// ============================================================

const styles =
  StyleSheet.create({

    container: {

      flex: 1,

      backgroundColor:
        'black',
    },


    centered: {

      flex: 1,

      justifyContent:
        'center',

      alignItems:
        'center',

      backgroundColor:
        'black',
    },


    infoText: {

      color:
        'white',

      fontSize:
        16,
    },


    statusContainer: {

      position:
        'absolute',

      bottom:
        45,

      alignSelf:
        'center',

      alignItems:
        'center',

      backgroundColor:
        'rgba(0,0,0,0.70)',

      paddingHorizontal:
        24,

      paddingVertical:
        14,

      borderRadius:
        18,

      minWidth:
        190,
    },


    statusBadge: {

      flexDirection:
        'row',

      alignItems:
        'center',

      marginBottom:
        5,
    },


    statusDot: {

      width:
        9,

      height:
        9,

      borderRadius:
        5,

      marginRight:
        7,
    },


    statusText: {

      color:
        'white',

      fontSize:
        12,

      fontWeight:
        '700',

      letterSpacing:
        1,
    },


    gestureText: {

      color:
        'white',

      fontSize:
        24,

      fontWeight:
        '800',

      marginTop:
        2,
    },


    confidenceText: {

      color:
        '#00FF88',

      fontSize:
        13,

      marginTop:
        4,
    },
  });