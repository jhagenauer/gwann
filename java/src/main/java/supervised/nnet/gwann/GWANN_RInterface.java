package supervised.nnet.gwann;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Map.Entry;
import java.util.Random;

import org.jblas.DoubleMatrix;

import supervised.SupervisedUtils;
import supervised.nnet.NNet.Optimizer;
import supervised.nnet.NNetUtils;
import supervised.nnet.NNetUtils.error_param;
import supervised.nnet.ReturnObject;
import supervised.nnet.Return_R;
import utils.GWUtils.GWKernel;
import utils.ListNormalizer;
import utils.Transformation;
import utils.Transformation.Transform;

public class GWANN_RInterface {
		
	public static Return_R run(
			double[][] xArray_train, double[] yArray_train, 
			double[][] W_train, // for CV/parameter estimation
			double[][] xArray_pred, 
			double[][] W_train_pred, // for prediction
			boolean norm,
			double nr_hidden, double batch_size, 
			String optim, 
			double eta_, 
			boolean linOut, 
			String krnl, 
			double bw_, 
			boolean adaptive, 
			String bwSearch, 
			double bwMin, double bwMax, double steps_,double iterations_,double cv_max_iterations,double cv_patience, double cv_folds_, double cv_repeats_,double permutations_,double threads, 
			int seed) {
				
		assert 
			xArray_train.length == W_train.length &  
			W_train.length == W_train[0].length; // quadratic
		
		GWKernel kernel;
		if (krnl.equalsIgnoreCase("gaussian"))
			kernel = GWKernel.gaussian;
		else if (krnl.equalsIgnoreCase("bisquare"))
			kernel = GWKernel.bisquare;
		else if (krnl.equalsIgnoreCase("boxcar"))
			kernel = GWKernel.boxcar;
		else if (krnl.equalsIgnoreCase("tricube"))
			kernel = GWKernel.tricube;
		else if (krnl.equalsIgnoreCase("exponential"))
			kernel = GWKernel.exponential;
		else
			throw new RuntimeException("Unknown kernel");
		
		Optimizer opt;
		if( optim.equalsIgnoreCase("nesterov") )
			opt = Optimizer.NAG;
		else if( optim.equalsIgnoreCase("momentum"))
			opt = Optimizer.Momentum;
		else if( optim.equalsIgnoreCase("sgd"))
			opt = Optimizer.SGD;
		else if( optim.equalsIgnoreCase("adam_exp"))
			opt = Optimizer.AdamW;
		else if( optim.equalsIgnoreCase("adam"))
			opt = Optimizer.Adam;
		else
			throw new RuntimeException("Unknown optimizer");

		final int steps = (int)steps_ < 0 ? 10 : (int)steps_;
		int cv_folds = (int)cv_folds_, cv_repeats = (int)cv_repeats_, permutations = (int)permutations_, iterations = (int)iterations_;
		double[] eta = new double[] { eta_, eta_};
				
		DoubleMatrix W = new DoubleMatrix(W_train);
		List<Entry<List<Integer>, List<Integer>>> innerCvList = SupervisedUtils.getKFoldCVList( (int)cv_folds, (int)cv_repeats, xArray_train.length, new Random(seed));
		
		List<double[]> xTrain_list = Arrays.asList(xArray_train);
		List<double[]> yTrain_list = new ArrayList<>();
		for( double d : yArray_train )
			yTrain_list.add( new double[] {d} );	
		
		List<double[]> xPred_list = Arrays.asList(xArray_pred);
		List<double[]> yPred_list = new ArrayList<>();
		for( int i = 0; i < xArray_pred.length; i++ )
			yPred_list.add( new double[] { Double.NaN } );
						
		List<Double> v = new ArrayList<>();
		for (double w : W.data)
			v.add(w);
		v = new ArrayList<>(new HashSet<>(v));
		Collections.sort(v);
		
		double min = bwMin < 0 ? ( adaptive ? 5 : W.min() / 4 ) : bwMin;
		double max = bwMax < 0 ? ( adaptive ? W.rows / 2 : W.max() / 2 ) : bwMax;
				
		double bestValBw = adaptive ? (int) (min + (max - min) / 2) : min + (max - min) / 2;
		int best_its = -1;
		
		boolean fast_cv = false;
		
		double bestValError = Double.POSITIVE_INFINITY;
		double lambda = 0.0;
		
		Transformation[] respTrans = norm ? new Transformation[] {new Transformation(Transform.zScore)} : new Transformation[] {};
		Transformation[] explTrans = norm ? new Transformation[] {new Transformation(Transform.zScore)} : new Transformation[] {};
								
		if( bw_ > 0 && iterations > 0 ) { // bw and its are given
			System.out.println("Iterations and bandwidth given. cv_max_iterations and cv_patience are ignored.");
			List<List<Double>> errors = GWANNUtils.getErrors_CV(xTrain_list, yTrain_list, W, innerCvList, kernel, new double[] {bw_}, adaptive, eta, (int)batch_size, opt, new int[] {(int)nr_hidden}, (int)iterations, Integer.MAX_VALUE, (int)threads, lambda, explTrans, respTrans, (double[][][])null, seed, fast_cv );
			double[] m = NNetUtils.getErrorParameters(errors,error_param.last);
			
			bestValError = m[0];
			bestValBw = bw_;
			best_its = (int)m[1]+1;			
		
		} else if( bw_ > 0 && iterations < 0 ) {
			System.out.println("Pre-specified bandwidth...");
			List<List<Double>> errors = GWANNUtils.getErrors_CV(xTrain_list, yTrain_list, W, innerCvList, kernel, new double[] {bw_}, adaptive, eta, (int)batch_size, opt, new int[] {(int)nr_hidden}, (int)cv_max_iterations, (int)cv_patience, (int)threads, lambda, explTrans, respTrans, (double[][][])null, seed, fast_cv );
			double[] m = NNetUtils.getErrorParameters(errors,error_param.argmin_mean);
			
			bestValError = m[0];
			bestValBw = bw_;
			best_its = (int)m[1]+1;
		} else if( ( bwSearch.equalsIgnoreCase("goldenSection") || bwSearch.equalsIgnoreCase("golden_section") ) && iterations < 0 ) { // determine best bw using golden section search 
			System.out.println("Golden section search...");
			double[] m = GWANNUtils.getParamsWithGoldenSection(min, max, xTrain_list, yTrain_list, W, innerCvList, kernel, adaptive, eta, (int)batch_size, opt, new int[] {(int)nr_hidden}, (int)cv_max_iterations, (int)cv_patience, (int)threads, lambda, explTrans, respTrans, null, seed);
						
			double f = getTrainFraction(innerCvList, xTrain_list.size() );
			bestValBw = cvBandwidthToFull( m[1], f, adaptive);
			
			bestValError = m[0];
			best_its = (int)m[2]+1;
		} else if( iterations < 0 ){ // determine best bw using grid search or local search routine 			
			System.out.println("Grid search...");
			
			List<Double> ll = new ArrayList<>();			
			for( double a = min; a <=max; a+= (max-min)/steps )
				if (adaptive)
					ll.add((double) Math.round(a));
				else
					ll.add(a);
					
			ll = new ArrayList<Double>( new HashSet<Double>(ll) ); // remove duplicates
			Collections.sort(ll);
			System.out.println("To test: "+ll);
			for (double bw : ll) {				
				List<List<Double>> errors = GWANNUtils.getErrors_CV(xTrain_list, yTrain_list, W, innerCvList, kernel, new double[] {bw}, adaptive, eta, (int)batch_size, opt, new int[] {(int)nr_hidden}, (int)cv_max_iterations, (int)cv_patience, (int)threads, lambda, explTrans, respTrans, (double[][][])null, seed, fast_cv);
				
				int max_it = 0;
				for( List<Double> e : errors)
					max_it = Math.max(e.size(),max_it);
				
				double[] mm = NNetUtils.getErrorParameters(errors,error_param.argmin_mean);
				if (mm[0] < bestValError) {
					
					double f = getTrainFraction(innerCvList, xTrain_list.size() );
					bestValBw = cvBandwidthToFull( bw, f, adaptive);
					
					bestValError = mm[0];
					best_its = (int)mm[1]+1;
				}
				System.out.println(bw+" "+Arrays.toString(mm)+","+max_it);
			}			
		} else 
			throw new RuntimeException("Combination of bandwith/iterations not implemented yet!");
		
		System.out.println("Cross-validation results for hyperparameter search (folds: "+cv_folds+", repeats: "+cv_repeats+"):");
		if( bw_ < 0 ) {
			System.out.println("* Bandwidth: " + bestValBw);
		}
		if( iterations < 0 ) 
			System.out.println("* Iterations: " + best_its);
		System.out.println("* RMSE: " + bestValError);
		
		double[][][] imp = null;
		if( permutations > 0 ) { // importance
			System.out.println("Calculating feature importance...");
			ReturnObject bg = GWANNUtils.buildGWANN(
					xTrain_list, yTrain_list,
					xTrain_list, yTrain_list, W, 
					new int[] { (int)nr_hidden }, eta, opt, (int)batch_size, best_its, Integer.MAX_VALUE, kernel, adaptive && bw_ < 0 ? new double[] {Math.round(bestValBw*100/90)} : new double[] {bestValBw}, adaptive, lambda, explTrans, respTrans,null,seed);
						
			double[][] preds = bg.prediction.toArray(new double[][] {});
			
			List<double[]> xTrain_l = new ArrayList<>();
			for( double[] d : xTrain_list ) 
				xTrain_l.add(d);
			new ListNormalizer(explTrans, xTrain_l);
			
			List<double[]> yTrain_l = new ArrayList<>();
			for( double[] d : yTrain_list ) {
				double[] t = new double[yTrain_list.size()];
				for( int i = 0; i < t.length; i++ )
					t[i] = d[0];
			}
			ListNormalizer ln = new ListNormalizer(respTrans, yTrain_l);
									
			imp = new double[xArray_train[0].length][preds.length][preds[0].length];
			for( int i = 0; i < xArray_train[0].length; i++ ) { // for each variable
				System.out.println("Feature "+i);
												
				double[][] copy = new double[xTrain_l.size()][];
				for( int k = 0; k < copy.length; k++ )
					copy[k] = Arrays.copyOf(xTrain_l.get(k), xTrain_l.get(k).length);
								
				List<Double> l = new ArrayList<>();
				for( int k = 0; k < copy.length; k++ )
					l.add(copy[k][i]);
				
				for( int j = 0; j < permutations; j++ ) {	
					
					Collections.shuffle(l);
					for( int k = 0; k < l.size(); k++ )
						copy[k][i] = l.get(k);
					
					List<double[]> preds_ = new ArrayList<double[]>();
					for( double[] d : copy )
						preds_. add( bg.nnet.present( d ) );
					ln.denormalize(preds_);
					
					for( int k = 0; k < preds.length; k++ )
						for( int p = 0; p < preds[0].length; p++ )
							imp[i][k][p] += ( Math.pow(preds_.get(k)[p] - yArray_train[k],2) - Math.pow(preds[k][p] - yArray_train[k],2) )/permutations;
				}			
			}
		}

		System.out.println("Building final model with"+(adaptive && bw_ < 0 ? " (adjusted) " : " ")+"bandwidth "+(adaptive && bw_ < 0 ?  Math.round(bestValBw*100/90) : bestValBw )+" and "+best_its+" iterations...");	
		long time = System.currentTimeMillis();
		ReturnObject tg = GWANNUtils.buildGWANN(
				xTrain_list, yTrain_list,
				xPred_list, yPred_list, new DoubleMatrix(W_train_pred), 
				new int[] { (int)nr_hidden }, eta, opt, (int)batch_size, best_its, Integer.MAX_VALUE, kernel, new double[] {bestValBw}, adaptive, lambda, explTrans, respTrans,null,seed);
		double secs = (System.currentTimeMillis()-time)/1000;			
		Return_R ro = new Return_R();
		
		ro.predictions = tg.prediction.toArray( new double[][] {} );
		ro.importance = imp;
		ro.weights = tg.nnet.weights;
		ro.its = best_its;
		ro.bw = bestValBw;
		ro.secs = secs;
		ro.ro = tg;
		return ro;			
	}
	
	public static double[][] predict( ReturnObject ro, double[][] xArray_pred ) {
		List<double[]> xPred_list = Arrays.asList(xArray_pred);
		List<double[]> l = ro.predict(xPred_list);
		
		double[][] d = new double[l.size()][];
		for( int i = 0; i < l.size(); i++ )
			d[i] = l.get(i);
		return d;
	}
	
	public static void main(String[] args ) {
		Random r = new Random(111);
		
		double[][] xArray = new double[1000][];
		double[] yArray = new double[xArray.length];
		double[][] xArray_pred = xArray;
		
		for( int i = 0; i < xArray.length; i++ ) {
			double x1 = r.nextGaussian();
			double x2 = r.nextGaussian();
			double y = 2*x1 + Math.pow(x2,2) + r.nextGaussian();
			xArray[i] = new double[] {x1,x2};
			yArray[i] = y;
		}
		
		double[][] w = new double[xArray.length][xArray.length];
		for( int i = 0; i < xArray.length; i++ )
			for( int j = 0; j < xArray.length; j++ )
				w[i][j] = r.nextDouble();
				
		{
			
			Return_R rr = GWANN_RInterface.run(
					xArray, yArray, w, 
					xArray_pred, w,
					true, // norm
					4, // hidden
					50, // batch size
					"nesterov", 
					0.1, // learning rate 
					true, // lin out
					"gaussian", 
					20, // bw 
					true, // adaptive
					"golden", 
					5, // bw_min
					50, // bw_max
					5, // steps
					-1, // iterations 
					Integer.MAX_VALUE, // cv_max_iterations
					100, // patience
					10, // folds
					1, // repeats
					-1, // permutations
					1, // threads
					0 // seed
					); 
		}	
	}
	
	public static double getTrainFraction( List<Entry<List<Integer>, List<Integer>>> cvList, int n ) {
		double s = 0;
		for( Entry<List<Integer>, List<Integer>> e : cvList )
			s += e.getKey().size();
		return s / ( (double)cvList.size() * n );
	}

	/** CV-selected bandwidth -> bandwidth for the full data: an adaptive bandwidth (number of neighbours) is divided by the training fraction and rounded, a fixed (distance) bandwidth stays as it is. */
	public static double cvBandwidthToFull( double bw, double trainFraction, boolean adaptive ) {
		return adaptive ? Math.rint( bw / trainFraction ) : bw;
	}
}